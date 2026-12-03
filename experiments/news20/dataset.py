"""Prepare reusable text and vector artefacts without fitting on test data."""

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


def prepare_news20(cache_root: Path) -> tuple[Path, bool]:
    """Return (cache path, cache hit). Build in a temporary directory first."""
    cache_root = Path(cache_root)
    target = cache_root / CACHE_NAME
    expected = ["manifest.json", "features.json"] + [
        f"{split}.{suffix}" for split in SPLITS for suffix in ("jsonl", "npz")
    ]
    if target.exists():
        if not all((target / file).is_file() for file in expected):
            raise RuntimeError(f"Incomplete cache at {target}; rename it before rebuilding.")
        return target, True

    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".news20-", dir=cache_root) as scratch:
        work = Path(scratch) / CACHE_NAME
        work.mkdir()
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     dtype=np.float32)
        sizes = {}
        target_names = None
        for split in tqdm(SPLITS, desc="Preparing 20 Newsgroups", unit="split"):
            dataset = fetch_20newsgroups(subset=split, remove=REMOVE, shuffle=False)
            if target_names is not None and dataset.target_names != target_names:
                raise RuntimeError("Newsgroup label order differs across splits.")
            target_names = dataset.target_names
            features = (vectorizer.fit_transform(dataset.data) if split == "train"
                        else vectorizer.transform(dataset.data))
            sp.save_npz(work / f"{split}.npz", features.tocsr())
            with (work / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for i, (text, label) in enumerate(zip(dataset.data, dataset.target)):
                    out.write(json.dumps({"id": f"{split}-{i:05d}", "text": text,
                                          "label": target_names[int(label)]}) + "\n")
            sizes[split] = list(features.shape)
        (work / "features.json").write_text(
            json.dumps(vectorizer.get_feature_names_out().tolist()), encoding="utf-8"
        )
        (work / "manifest.json").write_text(json.dumps({
            "version": CACHE_NAME, "dataset": "20 Newsgroups by date", "splits": sizes,
            "target_names": target_names, "removed": REMOVE, "shuffle": False,
            "vectorizer": {"type": "tfidf", "ngram_range": [1, 2], "min_df": 2,
                           "sublinear_tf": True, "dtype": "float32", "fit_split": "train"},
            "scikit_learn": sklearn.__version__,
        }, indent=2) + "\n", encoding="utf-8")
        try:
            os.rename(work, target)
        except OSError:
            if all((target / file).is_file() for file in expected):
                return target, True
            raise
    return target, False

