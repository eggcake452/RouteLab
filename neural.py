"""Optional local ONNX retrieval. Downloads are explicit and pinned by SHA-256."""

import argparse
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(os.environ.get("ROUTELAB_MODELS", "models"))
ARTIFACTS = {
    "embed": (
        "Xenova/bge-small-zh-v1.5",
        "75c43b069aac4d136ba6bc1122f995fedcfd2781",
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
    "rank": (
        "Xenova/bge-reranker-base",
        "280bcc27a84e0b898c251e06fddb25171bd9b101",
        "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
        "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    ),
}


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare(download=False):
    for role, (repo, rev, weights, tokenizer) in ARTIFACTS.items():
        for remote, digest in [
            ("onnx/model_quantized.onnx", weights),
            ("tokenizer.json", tokenizer),
        ]:
            dest = ROOT / role / Path(remote).name
            if valid(dest, digest):
                continue
            if not download:
                raise ValueError("本地模型缺失或校验失败。请运行 python neural.py --download")
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".part")
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{remote}"
            with urllib.request.urlopen(url, timeout=120) as src, temp.open("wb") as sink:
                shutil.copyfileobj(src, sink)
            if not valid(temp, digest):
                raise ValueError(f"校验失败 {remote}")
            temp.replace(dest)


class Encoder:
    def __init__(self, role):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = ROOT / role
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length=128)
        self.tok.enable_padding(
            pad_id=1 if role == "rank" else 0, pad_token="<pad>" if role == "rank" else "[PAD]"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.runner = ort.InferenceSession(
            str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.fields = {i.name for i in self.runner.get_inputs()}

    def __call__(self, texts):
        batch = self.tok.encode_batch(texts)
        mapping = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        feed = {
            key: np.asarray([getattr(e, mapping[key]) for e in batch], dtype=np.int64)
            for key in self.fields
        }
        return self.runner.run(None, feed)[0]


class NeuralIndex:
    def __init__(self, rows):
        prepare()
        self.rows = rows
        self.embed = Encoder("embed")
        self.cross = Encoder("rank")
        self.docs = [t.name + " " + t.description + " " + t.phrase for t in rows]
        self.text = {t.id: doc for t, doc in zip(rows, self.docs)}
        self.index = np.vstack(
            [self.encode(self.docs[i : i + 32]) for i in range(0, len(rows), 32)]
        )

    def encode(self, texts):
        x = self.embed(texts)[:, 0, :]
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def dense(self, q):
        scores = self.index @ self.encode([q])[0]
        return [(self.rows[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:20]]

    def rank(self, q, lexical, dense=None):
        dense = self.dense(q) if dense is None else dense
        # Reciprocal rank fusion before the pairwise cross-encoder.
        votes = {}
        for ranking in (lexical, dense):
            for pos, (t, _) in enumerate(ranking):
                votes[t] = votes.get(t, 0) + 1 / (20 + pos)
        shortlist = sorted(votes, key=votes.get, reverse=True)[:20]
        logits = self.cross([(q, self.text[t.id]) for t in shortlist]).ravel()
        lexical_scores = dict(lexical)
        scored = [
            (t, 0.5 * lexical_scores.get(t, 0) + 1 / (1 + np.exp(-float(logit))))
            for t, logit in zip(shortlist, logits)
        ]
        return sorted(scored, key=lambda pair: -pair[1])


def evaluate():
    import pandas as pd

    from catalog import registry
    from router import Router
    from study import challenge_cases

    rows = registry(1000)
    router = Router(rows)
    index = NeuralIndex(rows)
    records = []
    for q, goal, _ in challenge_cases(rows):
        t0 = perf_counter()
        lex = router.retrieve(q, "自适应门控")
        t1 = perf_counter()
        dense = index.dense(q)
        t2 = perf_counter()
        ranked = index.rank(q, lex, dense)
        t3 = perf_counter()
        for label, order, dt in [
            ("词法", lex, t1 - t0),
            ("向量", dense, t2 - t1),
            ("混合精排", ranked, t3 - t0),
        ]:
            ids = [t.id for t, _ in order]
            records.append(
                {
                    "输入": q,
                    "方案": label,
                    "目标": goal,
                    "首位": ids[0],
                    "命中1": int(goal == ids[0]),
                    "命中5": int(goal in ids[:5]),
                    "毫秒": dt * 1000,
                }
            )
    df = pd.DataFrame(records)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/neural.csv", index=False, encoding="utf-8-sig")
    print(df.groupby("方案")[["命中1", "命中5", "毫秒"]].mean().round(4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    prepare(args.download)
    if args.evaluate:
        evaluate()
