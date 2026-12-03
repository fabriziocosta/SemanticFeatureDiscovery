"""Prepare reusable text and vector artefacts without fitting on test data."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
try:
    from tqdm.auto import tqdm
except ImportError:  # Data preparation remains usable without notebook extras.
    def tqdm(iterable, **kwargs):
        return iterable

from semantic_feature_discovery.cache import load_documents, load_vectors

CACHE_NAME = "news20-tfidf-v1"
SPLITS = ("train", "test")
REMOVE = ("headers", "footers", "quotes")


def cache_name(*, per_class=None, seed=42, remove=REMOVE, ngram_range=(1, 2),
               min_df=2, sublinear_tf=True):
    if per_class is None and tuple(remove) == REMOVE and tuple(ngram_range) == (1, 2) and min_df == 2 and sublinear_tf:
        return CACHE_NAME
    key = hashlib.sha256(json.dumps([per_class, seed if per_class is not None else None,
                                     remove, ngram_range, min_df, sublinear_tf]).encode()).hexdigest()[:10]
    return f"{CACHE_NAME}-{per_class or 'all'}pc-{key}"


def prepare_news20(cache_root: Path, *, per_class=None, seed=42, remove=REMOVE,
                   ngram_range=(1, 2), min_df=2, sublinear_tf=True) -> tuple[Path, bool]:
    """Return (cache path, cache hit). Build in a temporary directory first."""
    cache_root = Path(cache_root)
    if per_class is not None and (isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1):
        raise ValueError("num_instances_per_class must be a positive integer or None.")
    name = cache_name(per_class=per_class, seed=seed, remove=remove, ngram_range=ngram_range,
                      min_df=min_df, sublinear_tf=sublinear_tf)
    target = cache_root / name
    expected = ["manifest.json", "features.json"] + [
        f"{split}.{suffix}" for split in SPLITS for suffix in ("jsonl", "npz")
    ]
    if target.exists():
        if not all((target / file).is_file() for file in expected):
            raise RuntimeError(f"Incomplete cache at {target}; rename it before rebuilding.")
        return target, True

    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".news20-", dir=cache_root) as scratch:
        work = Path(scratch) / name
        work.mkdir()
        vectorizer = TfidfVectorizer(ngram_range=tuple(ngram_range), min_df=min_df, sublinear_tf=sublinear_tf,
                                     dtype=np.float32)
        sizes = {}
        target_names = None
        for split in tqdm(SPLITS, desc="Preparing 20 Newsgroups", unit="split"):
            dataset = fetch_20newsgroups(subset=split, remove=tuple(remove), shuffle=False)
            if target_names is not None and dataset.target_names != target_names:
                raise RuntimeError("Newsgroup label order differs across splits.")
            target_names = dataset.target_names
            labels = np.asarray(dataset.target)
            if per_class is None:
                indices = np.arange(len(labels))
            else:
                rng = np.random.default_rng(seed + SPLITS.index(split))
                indices = np.sort(np.concatenate([
                    rng.choice(group, size=min(per_class, len(group)), replace=False)
                    for label in np.unique(labels) for group in [np.flatnonzero(labels == label)]
                ]))
            texts = [dataset.data[i] for i in indices]
            features = (vectorizer.fit_transform(texts) if split == "train"
                        else vectorizer.transform(texts))
            sp.save_npz(work / f"{split}.npz", features.tocsr())
            with (work / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for i, text in zip(indices, texts):
                    label = labels[i]
                    out.write(json.dumps({"id": f"{split}-{i:05d}", "text": text,
                                          "label": target_names[int(label)]}) + "\n")
            sizes[split] = list(features.shape)
        (work / "features.json").write_text(
            json.dumps(vectorizer.get_feature_names_out().tolist()), encoding="utf-8"
        )
        (work / "manifest.json").write_text(json.dumps({
            "version": name, "num_instances_per_class": per_class, "seed": seed, "dataset": "20 Newsgroups by date", "splits": sizes,
            "target_names": target_names, "removed": list(remove), "shuffle": False,
            "vectorizer": {"type": "tfidf", "ngram_range": list(ngram_range), "min_df": min_df,
                           "sublinear_tf": sublinear_tf, "dtype": "float32", "fit_split": "train"},
            "scikit_learn": sklearn.__version__,
        }, indent=2) + "\n", encoding="utf-8")
        try:
            os.rename(work, target)
        except OSError:
            if all((target / file).is_file() for file in expected):
                return target, True
            raise
    return target, False

