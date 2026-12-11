"""Reuse the baseline's fitted transforms to retrieve LLM scoring candidates."""
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class RetrievalIndex:
    vectorizer: object
    lexical_components: np.ndarray
    lexical: np.ndarray
    semantic_components: np.ndarray | None = None
    semantic: np.ndarray | None = None

    def rankings(self, queries, top_k, *, embed=None, semantic_weight=.5):
        """Yield one deterministic, exact top-K list per query; never allocate an N × Q score matrix."""
        words = self.vectorizer.transform(queries)
        lexical = project(words, self.lexical_components)
        semantic = None
        if embed is not None and semantic_weight:
            if self.semantic is None:
                raise ValueError("Hybrid scoring requires a hybrid text baseline. Choose Next to build one.")
            semantic = project(embed(queries), self.semantic_components)
        k = min(top_k, len(self.lexical))
        for j, query in enumerate(lexical):
            has_words = bool(np.any(query))
            if semantic is None and not has_words:
                # An out-of-vocabulary query has no evidence for lexical retrieval.
                yield np.empty(0, dtype=int)
                continue
            if semantic is None:
                scores = self.lexical @ query
            else:
                scores = self.semantic @ semantic[j]
                if has_words and semantic_weight < 1:
                    scores = semantic_weight * scores + (1-semantic_weight) * (self.lexical @ query)
            yield top_indices(scores, k)


def project(values, components):
    """A zero-row component matrix denotes the one-column identity transform."""
    if len(components):
        values = values @ components.T
    elif hasattr(values, "toarray"):
        values = values.toarray()
    return normalize(np.asarray(values, dtype=np.float32))


def top_indices(scores, k):
    if k == 0:
        return np.empty(0, dtype=int)
    cutoff = np.partition(scores, len(scores)-k)[len(scores)-k]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:k-len(above)]
    rows = np.concatenate((above,ties))
    return rows[np.lexsort((rows,-scores[rows]))]


def candidate_mask(n_documents, n_questions, rankings):
    checked = np.zeros((n_documents,n_questions),dtype=bool)
    for j,rows in enumerate(rankings):
        checked[rows,j] = True
    return checked


def audit_rankings(positive, rankings):
    """Measure retained positives against exhaustive decisions at the same budget."""
    positive = np.asarray(positive,dtype=bool)
    n_positive = int(positive.sum())
    found = checked = 0
    per_question = []
    for j, rows in enumerate(rankings):
        hits = int(positive[rows,j].sum())
        total = int(positive[:,j].sum())
        found += hits
        checked += len(rows)
        per_question.append({"checked":len(rows),"positives":total,"found":hits,
                             "recall":hits/total if total else None})
    return {"checked":checked,"positives":n_positive,"found":found,
            "recall":found/n_positive if n_positive else None,
            "yes_per_pair":found/checked if checked else None,
            "per_question":per_question}
