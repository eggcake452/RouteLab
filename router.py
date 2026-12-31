"""Retrieval, deterministic model substitutes and a learned escalation gate."""

import re
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from catalog import samples
from retrieval import PhraseIndex, Postings

LEARNED = ("学习门控", "短语门控", "自适应门控")
OPTIMIZED = LEARNED[1:]

MODES = (
    "全量大模型",
    "向量小模型",
    "混合小模型",
    "精排小模型",
    "固定门控",
    "学习门控",
    "精排大模型",
    *OPTIMIZED,
)


def tokens(s):
    # Approximation only, independent of any provider tokenizer.
    return len(re.findall(r"[^\x00-\x7F]|[A-Za-z0-9_]{1,4}|[^\w\s]", s))


def choose(q, pool, large=False):
    """No target labels or test metadata are available here."""
    if large:
        q = re.split("只需|，请|但是|而是", q)[-1]

    def score(t):
        obj = 3 * (t.obj in q)
        act = 2 * (t.verb in q)
        if large:
            obj = max(obj, 3 * (t.alias in q))
            act = max(act, 2 * (t.synonym in q or t.phrase in q))
            act += 0.02 * len(t.verb) if t.verb in q else 0
        return obj + act

    return max(pool, key=score)


class Router:
    def __init__(self, rows, seed=42):
        self.rows = rows
        self.seed = seed
        docs = [t.name + " " + t.description for t in rows]
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
        self.X = self.vec.fit_transform(docs)
        self.bow = CountVectorizer(analyzer="char", ngram_range=(2, 2))
        B = self.bow.fit_transform(docs).astype(float).tocsr()
        df = np.asarray((B > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (len(rows) - df + 0.5) / (df + 0.5))
        dl = np.asarray(B.sum(axis=1)).ravel()
        # Precompute BM25 contributions once, with k1=1.5 and b=0.75.
        norm = 1.5 * (0.25 + 0.75 * dl / dl.mean())
        B.data = idf[B.indices] * 2.5 * B.data / (B.data + np.repeat(norm, np.diff(B.indptr)))
        self.bm = B
        self.phrases = PhraseIndex(rows)
        self.fast_vec = Postings(self.vec, self.X)
        self.fast_bm = Postings(self.bow, self.bm)
        self.sizes = {t.id: tokens(t.prompt) for t in rows}
        self.full = sum(self.sizes.values())
        self.gates = {}

    @property
    def model(self):
        """The original fixed-five classifier, for callers of the first version."""
        return self.gates.get("学习门控", (None, None))[0]

    def supports(self, q):
        """Require a matching object and action on the same tool in the demo."""
        return any(
            (t.obj in q or t.alias in q) and (t.verb in q or t.synonym in q or t.phrase in q)
            for t in self.rows
        )

    def retrieve(self, q, mode):
        if mode in OPTIMIZED:
            q = self.phrases.expand(q)
            v = self.fast_vec.score(q)
            b = self.fast_bm.score(q)
        else:
            v = (self.X @ self.vec.transform([q]).T).toarray().ravel()
            if mode != "向量小模型":
                b = (self.bm @ self.bow.transform([q]).T).toarray().ravel()
        s = v
        if mode != "向量小模型":
            s = 0.55 * v + 0.45 * b / max(b.max(), 1e-8)
        idx = np.argsort(-s, kind="stable")[:20]
        ranked = [(self.rows[i], float(s[i])) for i in idx]
        if mode not in ("向量小模型", "混合小模型"):

            def rerank(pair):
                t, base = pair
                return (
                    base
                    + 0.35 * (t.obj in q or t.alias in q)
                    + 0.3 * (t.verb in q or t.synonym in q)
                    + 0.2 * (t.name in q)
                )

            ranked = sorted([(t, rerank((t, s))) for t, s in ranked], key=lambda x: -x[1])
        return ranked

    @staticmethod
    def shortlist(q, ranked, mode):
        """Shrink only for clear literal matches with a sizeable lead."""
        top, score = ranked[0]
        narrow = (
            mode == "自适应门控"
            and score - ranked[1][1] >= 0.35
            and (top.obj in q or top.alias in q)
            and (top.verb in q or top.synonym in q or top.phrase in q)
            and not re.search("不|别|只需|而是|但是", q)
        )
        return [tool for tool, _ in ranked[: 2 if narrow else 5]]

    def features(self, q, ranked, pick):
        gap = ranked[0][1] - ranked[1][1]
        return [
            ranked[0][1],
            gap,
            len(q),
            int(pick.obj in q),
            int(pick.verb in q),
            int(pick == ranked[0][0]),
            int(bool(re.search("不用|不要|而是|只需", q))),
            len({t.verb for t, _ in ranked if t.verb in q}),
        ]

    def fit(self):
        """Predict a successful correction, not simply a small-model error."""
        training = {mode: ([], []) for mode in LEARNED}
        for q, gold, _ in samples(self.rows, "train", self.seed):
            baseline = self.retrieve(q, "学习门控")
            expanded = self.retrieve(q, "短语门控")
            for mode, (X, y) in training.items():
                ranked = expanded if mode in OPTIMIZED else baseline
                pool = self.shortlist(q, ranked, mode)
                small = choose(q, pool)
                big = choose(q, pool, True)
                X.append(self.features(q, ranked, small))
                y.append(int(small.id != gold and big.id == gold))
        for mode, (X, y) in training.items():
            model = None
            if len(set(y)) > 1:
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
                model.fit(X, y)
            self.gates[mode] = (model, float(np.mean(y)))
        return self

    def run(self, q, mode="学习门控", threshold=0.25, prices=(1.0, 20.0)):
        if mode not in MODES or not q.strip():
            raise ValueError("请检查模式和输入")
        if mode in LEARNED and mode not in self.gates:
            raise RuntimeError("请先调用 fit() 训练门控")
        if len(prices) != 2 or any(not np.isfinite(p) or p < 0 for p in prices):
            raise ValueError("需提供两种模型的非负单价")
        start = perf_counter()
        small = None
        risk = None
        if mode == MODES[0]:
            pool, ranked, size = self.rows, [], self.full
            upgrade = True
        else:
            ranked = self.retrieve(q, mode)
            pool = self.shortlist(q, ranked, mode)
            size = sum(self.sizes[t.id] for t in pool)
            upgrade = mode == "精排大模型"
            if not upgrade:
                small = choose(q, pool)
                if mode in LEARNED:
                    x = self.features(q, ranked, small)
                    model, constant = self.gates[mode]
                    risk = model.predict_proba([x])[0, 1] if model is not None else constant
                    upgrade = risk >= threshold
                elif mode == "固定门控":
                    upgrade = ranked[0][1] - ranked[1][1] < 0.12
        pick = choose(q, pool, True) if upgrade else small
        per_call = size + tokens("选择一个工具，只返回编号。" + q)
        st = (per_call + tokens(small.id)) if small else 0
        lt = (per_call + tokens(pick.id)) if upgrade else 0
        elapsed = (perf_counter() - start) * 1000
        return {
            "tool": pick,
            "small": small,
            "large": upgrade,
            "risk": risk,
            "ranked": ranked,
            "pool": pool,
            "tokens": st + lt,
            "cost": (st * prices[0] + lt * prices[1]) / 1e6,
            "ms": elapsed,
        }
