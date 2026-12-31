"""Small-catalog retrieval with a read-only inverted index."""

from collections import Counter, defaultdict
from math import sqrt

import numpy as np


class PhraseIndex:
    """Expand unambiguous catalog phrases without inspecting target labels."""

    def __init__(self, rows):
        meanings = defaultdict(set)
        for t in rows:
            for term in (t.verb, t.synonym, t.phrase):
                meanings[term].add(t.verb)
        self.terms = sorted(meanings, key=len, reverse=True)
        self.rewrite = {
            term: next(iter(verbs)) for term, verbs in meanings.items() if len(verbs) == 1
        }

    def expand(self, q):
        # A nested expression such as 订阅 in 取消订阅 must not add a second intent.
        additions = []
        covered = set()
        for term in self.terms:
            if term not in q:
                continue
            start = q.index(term)
            span = range(start, start + len(term))
            if not covered.isdisjoint(span):
                continue
            covered.update(span)
            verb = self.rewrite.get(term)
            if verb and verb not in q and verb not in additions:
                additions.append(verb)
        return " ".join([q, *additions])


class Postings:
    """Score only nonzero query terms in a precomputed term-document matrix."""

    def __init__(self, vectorizer, matrix):
        self.analyze = vectorizer.build_analyzer()
        self.vocab = vectorizer.vocabulary_
        self.idf = getattr(vectorizer, "idf_", None)
        self.columns = matrix.tocsc()
        self.columns.sum_duplicates()

    def score(self, q):
        scores = np.zeros(self.columns.shape[0])
        freqs = Counter(self.vocab[term] for term in self.analyze(q) if term in self.vocab)
        squared = 0.0
        mat = self.columns
        for column, count in freqs.items():
            weight = count
            if self.idf is not None:
                weight *= self.idf[column]
                squared += weight * weight
            start, stop = mat.indptr[column : column + 2]
            scores[mat.indices[start:stop]] += weight * mat.data[start:stop]
        if squared:
            scores /= sqrt(squared)
        return scores
