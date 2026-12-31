import unittest
from unittest.mock import patch

from catalog import registry
from experiment import tune
from planner import MODE, Planner
from provider import select, stub
from router import Router


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = Router(registry(100)).fit()
        cls.threshold, _ = tune(cls.router, mode=MODE)

    def setUp(self):
        self.p = Planner(self.router, self.threshold)

    def names(self, q):
        return [s.tool.name for s in self.p.plan(q) if s.tool]

    def test_negatives(self):
        for q in (
            "不要删除订单",
            "先别修改库存",
            "我不想删除邮件",
            "不要再删除订单",
            "查询订单，不要查询订单",
            "禁止导出邮件",
            "不要删除或修改订单",
            "已删除文件",
        ):
            with self.subTest(q=q):
                self.assertEqual(self.names(q), [])

    def test_qualified_intent(self):
        for q, target in [
            ("把订单存到本地，并且不要删除订单", "导出订单"),
            ("不要导出订单，我只要查一下发票", "查询发票"),
            ("我想知道有多少张发票，不要删除", "统计发票"),
            ("删除的文档还在回收站，能找回来吗", "恢复文件"),
            ("别更新库存，我要查询库存", "查询库存"),
        ]:
            self.assertEqual(self.names(q), [target])

    def test_ambiguous(self):
        for q in (
            "",
            "查询月球气压",
            "查询",
            "订单",
            "删除订单还是修改订单",
            "查看订单和库存",
            "不要处理订单，请删除订单",
        ):
            self.assertEqual(self.names(q), [])

    def test_sequence(self):
        self.assertEqual(self.names("导出发票，然后撤回上面的请求"), [])
        self.assertEqual(self.names("删除合同，算了"), [])
        self.assertEqual(self.names("先查询订单，再删除火星资料"), [])
        self.assertEqual(self.names("不要再把订单删除"), [])
        a, b = self.p.plan("先把订单导出，再删除邮件")
        self.assertEqual([a.tool.name, b.tool.name], ["导出订单", "删除邮件"])
        self.assertTrue(a.review and b.review)
        self.assertNotIn(a.route, ("缓存", "直接命中"))
        self.assertEqual(
            self.names("先查询订单，再统计订单，不要删除订单"), ["查询订单", "统计订单"]
        )

    def test_cache_and_feedback(self):
        first = self.p.plan("查询订单")[0]
        self.assertEqual((first.route, first.tokens), ("直接命中", 0))
        self.assertEqual(self.p.plan("查找购物单")[0].route, "缓存")
        self.assertEqual(self.names("不要查询订单"), [])
        self.p.session.feedback(first.tool, False)
        self.assertEqual(self.names("查询订单"), [])
        self.assertTrue(Planner(self.router, 0.25).plan("查询订单")[0].tool)
        self.p.session.feedback(first.tool, True)
        self.assertEqual(self.names("查看订单"), ["查询订单"])

    def test_budget_and_value(self):
        def disagree(query, pool, large=False):
            return pool[0] if large else pool[1]

        with patch("planner.choose", side_effect=disagree):
            p = Planner(self.router, 0, prices=(1, 0), budget=0.25)
            calls = [p.plan("导出订单")[0].large for _ in range(8)]
            self.assertEqual(calls, [False, False, False, True] * 2)
            p = Planner(self.router, 0, budget=1, value=0)
            self.assertFalse(p.plan("导出订单")[0].large)

    def test_mock_provider(self):
        pool = self.p.plan("查询订单")[0].pool
        with stub(pool[0].id) as url:
            reply = select("查询订单", pool, url=url, model="mock", rates=(1.0, 2.0))
            self.assertEqual(reply["id"], pool[0].id)
            self.assertAlmostEqual(reply["estimated_cost"], 106 / 1e6)
        with stub("other") as url, self.assertRaises(ValueError):
            select("查询订单", pool, url=url, model="mock")
        with self.assertRaises(ValueError):
            select("查询订单", pool, url="http://invalid.example", model="mock")
