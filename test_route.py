import unittest

from catalog import export, parse, registry, samples
from experiment import benchmark, error_breakdown, tune
from router import MODES, Router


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

    def test_comparison(self):
        table, df = benchmark(self.r, 0.15)
        self.assertEqual(len(df), 40 * len(MODES))
        self.assertTrue((table.准确率.iloc[1:] <= table.召回5.iloc[1:]).all())
        self.assertEqual(table.loc["全量大模型", "大模型调用率"], 1)
        self.assertEqual(table.loc["精排小模型", "大模型调用率"], 0)
        self.assertTrue(table.loc["全量大模型", ["召回20", "召回5"]].isna().all())
        self.assertTrue((df.groupby("题号").目标.nunique() == 1).all())
        misses = error_breakdown(df)
        self.assertEqual(len(misses), (df.query("方案 == '学习门控'").准确率 == 0).sum())
        self.assertTrue((misses.出错阶段.notna()).all())

    def test_ui(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py", default_timeout=45).run()
        self.assertFalse(app.exception)
        app.select_slider[0].set_value(100).run()
        app.text_input[0].set_value("查询月球气压").run()
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(app.warning)
        app.text_input[0].set_value("导出订单").run()
        self.assertEqual(app.metric[2].value, "导出订单")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.dataframe), 5)
