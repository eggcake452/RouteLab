"""Planner regressions for contextual language and deliberate abstention."""

import csv
import unittest
from pathlib import Path

from audit import audit, summarize, with_snapshot
from catalog import registry
from experiment import tune
from planner import MODE, Planner
from router import Router


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = Router(registry(1000), 42).fit()
        cls.threshold, _ = tune(cls.router, mode=MODE)

    def setUp(self):
        self.p = Planner(self.router, self.threshold)

    def test_context_examples(self):
        with (Path(__file__).parent / "docs/context.csv").open(encoding="utf-8-sig") as stream:
            for q, goal in list(csv.reader(stream))[1:]:
                with self.subTest(q=q):
                    self.p.session.cache.clear()
                    result = self.p.plan(q)
                    self.assertEqual(
                        [s.tool.name if s.tool else "澄清" for s in result], goal.split("|")
                    )

    def test_field_reference_and_review(self):
        step = self.p.plan("这张票据填错了，改一下金额")[0]
        self.assertEqual(step.tool.name, "修改发票")
        self.assertIn("前文", step.reason)
        self.assertTrue(step.review)
        self.assertFalse(self.p.session.cache)
        self.assertIsNone(self.p.plan("改一下金额")[0].tool)
        self.assertIsNone(self.p.plan("这张票据填错了，改一下外部系统")[0].tool)

    def test_no_destructive_guess(self):
        for q in (
            "这条工单处理完了，删除",
            "把退款单撤掉",
            "把任务撤掉，不要删除",
            "我没让你删除订单",
            "没有要求打印合同",
            "别把发票打在纸上",
            "帮我询问纸质版发票的价格",
            "查询账单还是导出账单",
        ):
            with self.subTest(q=q):
                self.assertTrue(all(step.tool is None for step in self.p.plan(q)))
        self.assertIn("撤回", self.p.plan("把订单撤掉")[0].reason)
        self.assertTrue(self.p.plan("请删除这张订单")[0].review)

    def test_scope_and_cache_guards(self):
        self.assertEqual(self.p.plan("统计项目里的任务")[0].tool.name, "统计任务")
        self.assertEqual(self.p.plan("任务总数")[0].route, "缓存")
        for q in (
            "不要统计任务",
            "统计任务和订单",
            "统计项目里的任务，不要统计任务",
            "任务和未知系统总数",
            "查询仓库或商品",
            "历史账单按金额升序，算了",
        ):
            with self.subTest(q=q):
                self.assertIsNone(self.p.plan(q)[0].tool)
        self.assertEqual(self.p.plan("先查询订单，不要再删除订单")[0].tool.name, "查询订单")

    def test_new_actions_stay_in_catalog(self):
        r = Router(registry(100))
        p = Planner(r, 0.5)
        self.assertIsNone(p.plan("需要一份订单纸质版")[0].tool)
        self.assertIsNone(p.plan("发票按金额降序排列")[0].tool)
        # A partial catalog may have a subscribe tool with no unsubscribe tool.
        p = Planner(Router(registry(803)), 0.25)
        self.assertIsNone(p.plan("取消订阅邮件")[0].tool)
        self.assertIsNone(p.plan("停止接收邮件提醒")[0].tool)

    def test_measure_coverage_separately(self):
        with (Path(__file__).parent / "docs/challenge.csv").open(encoding="utf-8-sig") as stream:
            cases = list(csv.reader(stream))[1:]
        result = audit(self.router, self.threshold, cases)
        stats = summarize(with_snapshot(result, "challenge")).set_index("方案")
        current = stats.loc["完整规划"]
        self.assertLess(current["应答却澄清"], stats.loc["上版规划", "应答却澄清"])
        self.assertEqual(current["错误建议"], 0)
        with self.assertRaises(ValueError):
            with_snapshot(result.iloc[::-1], "challenge")
