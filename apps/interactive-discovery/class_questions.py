"""Build one-vs-rest question prompts from labeled training documents."""
from collections import defaultdict
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def class_question_packets(documents, texts, rows):
    """Use all eligible texts for lexical geometry, then send bounded excerpts."""
    by_class = defaultdict(list)
    for row in rows:
        doc = documents[row]
        if doc.get("label") and doc.get("split") != "test":
            by_class[doc["label"]].append(row)
    classes = sorted(by_class)
    if len(classes) < 2:
        raise ValueError("Need at least two included classes with training documents.")
    if len(classes) > 100:
        raise ValueError("Limit the dataset to at most 100 classes before generating class questions.")

    corpus_rows = [row for name in classes for row in by_class[name]]
    try:
        vectors = TfidfVectorizer(max_features=15_000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit_transform(
            [texts[row] for row in corpus_rows])
    except ValueError as exc:
        raise ValueError("Need usable words in the labeled training documents.") from exc
    groups = np.repeat(np.arange(len(classes)),[len(by_class[name]) for name in classes])
    membership = sparse.csr_matrix((np.ones(len(groups)),(groups,np.arange(len(groups)))),
                                   shape=(len(classes),len(groups)))
    centers = normalize(membership @ vectors)
    positions = {name:np.flatnonzero(groups==j) for j,name in enumerate(classes)}
    similarities = (centers @ centers.T).toarray()
    typical = []
    for j,name in enumerate(classes):
        candidates = positions[name]
        similarity = (vectors[candidates] @ centers[j].T).toarray().ravel()
        typical.append(candidates[np.argsort(-similarity,kind="stable")])

    def example(index, role):
        row = corpus_rows[int(index)]
        return {"id":f"doc-{row}", "label":documents[row]["label"], "role":role,
                "text":texts[row][:1600]}

    for j,name in enumerate(classes):
        alternatives = [i for i in np.argsort(-similarities[j],kind="stable") if i!=j]
        near = alternatives[:4]
        # Cover the closest classes, then sample from the rest of the corpus.
        remaining = alternatives[4:]
        broad = [remaining[i] for i in np.linspace(0,len(remaining)-1,min(4,len(remaining)),dtype=int)]
        target = [example(i,"target") for i in typical[j][:6]]
        contrast = [example(typical[i][0],"contrast") for i in near+broad]
        if len(contrast) < 8:
            contrast.extend(example(i,"contrast") for k in near for i in typical[k][1:3])
        yield name,target+contrast[:8]


def question_identity(text):
    text = unicodedata.normalize("NFKC",text).casefold()
    return " ".join(re.findall(r"\w+",text))
