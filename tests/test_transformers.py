import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from experiments.news20.config import data_options
from experiments.news20 import dataset
from semantic_feature_discovery.clustering import ClusterDiscovery
from semantic_feature_discovery.models import Question
from semantic_feature_discovery.transformers import (
    QuestionFeatureTransformer, SemanticFeatureDiscoveryTransformer,
)


class FakeBackend:
    cache_identity = ("fake", "hockey", "v1")

    def score_document(self, text, questions):
        return [[.85, .1, .05] if "hockey" in text else [.05, .9, .05] for _ in questions]


BANK = (Question("Does the post mention hockey?", "Look for explicit mentions."),)


def test_fixed_transformer_clones_has_stable_names_and_works_in_pipeline(tmp_path):
    transformer = QuestionFeatureTransformer(BANK, backend_factory=FakeBackend,
                                             cache_path=tmp_path / "scores.sqlite")
    docs = ["hockey post", "hockey match", "unrelated topic", "gardening"]
    with pytest.raises(NotFittedError):
        transformer.transform(docs)
    copied = clone(transformer)
    assert not hasattr(copied, "questions_")
    X = copied.fit_transform(docs)
    assert X.shape == (4, 2)
    assert copied.get_feature_names_out().tolist() == [
        BANK[0].id + "__applicability", BANK[0].id + "__product"
    ]
    np.testing.assert_allclose(X[:, 1], [.85, .85, .05, .05])
    pipeline = make_pipeline(transformer, LogisticRegression())
    pipeline.fit(docs, ["sports", "sports", "other", "other"])
    assert pipeline.predict(["another hockey post", "some other post"]).tolist() == ["sports", "other"]


def test_discovery_keeps_screening_examples_out_of_prompts_and_freezes_bank(tmp_path):
    calls = []
    def generator(examples, *, mode, limit):
        calls.append((mode, [int(row["id"].split("-")[1]) for row in examples]))
        return BANK

    docs = [f"hockey post {i}" for i in range(8)] + [f"garden post {i}" for i in range(8)]
    y = ["sports"] * 8 + ["other"] * 8
    fitted = clone(SemanticFeatureDiscoveryTransformer(
        backend_factory=FakeBackend, question_generator=generator, cache_path=tmp_path / "score.sqlite"
    )).fit(docs, y)
    assert calls[0][0] == "supervised"
    assert not set(calls[0][1]).intersection(fitted.screening_indices_)
    assert fitted.questions_ == BANK
    assert fitted.transform(["hockey", "gardening"]).shape == (2, 2)
    assert len(calls) == 1


def test_cluster_discovery_uses_hdbscan_without_assigning_empty_rows():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(loc, .08, (20, 3))
                        for loc in ((1, 0, 0), (0, 1, 0), (-1, 0, 0))] + [np.zeros((1, 3))])
    cluster = clone(ClusterDiscovery(reference_components=None, embedder=PCA(n_components=2),
                                    min_cluster_size=12, min_samples=3))
    labels = cluster.fit_predict(x)
    assert np.unique(labels[labels >= 0]).size == 3
    assert labels[-1] == -1 and not cluster.valid_mask_[-1]
    assert np.isnan(cluster.embedding_[-1]).all()
    assert cluster.probabilities_.shape == labels.shape


def test_news20_class_cap_is_deterministic_and_part_of_cache_identity(monkeypatch, tmp_path):
    from types import SimpleNamespace

    def fetch(*, subset, **kwargs):
        labels = np.repeat([0, 1], 5)
        return SimpleNamespace(target_names=["a", "b"], target=labels,
                               data=["shared text classalpha"]*5+["shared text classbeta"]*5)

    monkeypatch.setattr(dataset, "fetch_20newsgroups", fetch)
    config = {"num_instances_per_class": 2, "seed": 17, "prepare": {"min_df": 1}}
    path, hit = dataset.prepare_news20(tmp_path, **data_options(config))
    assert not hit and path.name != dataset.CACHE_NAME
    from semantic_feature_discovery.cache import load_documents
    for split in ("train", "test"):
        rows = load_documents(path, split)
        assert [r["label"] for r in rows].count("a") == 2
        assert [r["label"] for r in rows].count("b") == 2
    assert dataset.prepare_news20(tmp_path, **data_options(config)) == (path, True)


def test_unsupervised_transformer_uses_training_geometry_and_freezes_questions(tmp_path):
    from sklearn.base import BaseEstimator

    class ToyClusters(BaseEstimator):
        def fit_predict(self, X):
            self.labels_ = np.repeat([0, 1], len(X.toarray()) // 2)
            self.reference_ = X.toarray()
            self.embedding_ = self.reference_[:, :2]
            return self.labels_

    calls = []
    def generator(examples, *, mode, limit):
        calls.append(mode)
        return BANK

    docs = ["hockey team playoff"] * 8 + ["garden rose seed"] * 8
    t = SemanticFeatureDiscoveryTransformer(
        backend_factory=FakeBackend, question_generator=generator, cluster_discovery=ToyClusters(),
        cache_path=tmp_path / "unsupervised.sqlite",
    ).fit(docs)
    assert calls == ["between_groups"]
    np.testing.assert_array_equal(t.cluster_labels_, [0] * 8 + [1] * 8)
    assert t.transform(["hockey", "garden"]).shape == (2, 2)
    assert calls == ["between_groups"]


def test_removed_clustering_option_keeps_hdbscan_cache_paths(tmp_path):
    import yaml
    from sklearn.cluster import HDBSCAN
    from experiments.news20.config import load_experiment, make_clusterer

    clusters = {"min_samples": 3, "min_cluster_size": 8, "selection_method": "eom"}
    base = {
        "seed": 42, "num_instances_per_class": 20, "max_classes": None,
        "paths": {"dataset_cache": "data/cache", "runs": "runs"},
        "prepare": {}, "discovery": {}, "decision": {},
    }
    path = tmp_path / "test.yaml"

    def load(clustering):
        path.write_text(yaml.safe_dump({**base, "clustering": clustering}))
        return load_experiment(tmp_path, path)

    legacy = load({**clusters, "method": "hdbscan", "dbscan_eps": 0.22})
    current = load(clusters)
    assert legacy.root == current.root
    assert legacy.config["clustering"] == current.config["clustering"] == clusters
    assert isinstance(make_clusterer(clusters), HDBSCAN)
    assert make_clusterer(clusters).min_cluster_size == 8
    with pytest.raises(ValueError, match="use HDBSCAN"):
        load({**clusters, "method": "dbscan", "dbscan_eps": 0.22})
