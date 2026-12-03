import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError

from semantic_feature_discovery.iterative import IterativeSemanticFeatureDiscovery
from semantic_feature_discovery.models import Question

BANK = tuple(Question(f"Is the post about topic {i}?", "Look for the exact topic.")
             for i in range(3))


class IdentityEmbedder(BaseEstimator):
    fits = []

    def __init__(self, n_components=3):
        self.n_components = n_components

    def fit_transform(self, X):
        type(self).fits.append(self)
        self.fitted_ = True
        dim = min(self.n_components, X.shape[1])
        return np.pad(X[:, :dim], ((0, 0), (0, self.n_components - dim)))


class Groups(BaseEstimator):
    fits = []

    def __init__(self, min_cluster_size=4):
        self.min_cluster_size = min_cluster_size

    def fit_predict(self, X):
        type(self).fits.append(self)
        self.labels_ = np.argmax(X, axis=1)
        return self.labels_


class FakeDecision:
    calls = []
    cache_identity = ("iterative-fake", "v1")

    def score_document(self, text, questions):
        type(self).calls.append((text, tuple(q.id for q in questions)))
        return [(0.9, 0.05, 0.05) if f"topic{BANK.index(q)}" in text else (0.05, 0.9, 0.05)
                for q in questions]


def test_three_rounds_clone_components_and_reuse_scores(tmp_path):
    IdentityEmbedder.fits.clear()
    Groups.fits.clear()
    FakeDecision.calls.clear()
    docs = [f"topic{c} message {i}" for c in range(3) for i in range(8)]
    x = np.repeat(np.eye(3), 8, axis=0)
    generated = []

    def generator(examples, *, mode, limit):
        generated.append(tuple(examples))
        return BANK

    instance = IterativeSemanticFeatureDiscovery(
        embedder=IdentityEmbedder(), clusterer=Groups(), n_iter=3, question_cap=2,
        reference_components=None, question_generator=generator,
        backend_factory=FakeDecision, cache_path=tmp_path / "scores.sqlite",
        within_limit=0, screening_per_group=2,
    )
    t = clone(instance).set_params(embedder__n_components=3, clusterer__min_cluster_size=5)
    with pytest.raises(NotFittedError):
        t.transform(docs)
    # These labels are intentionally useless; they must not affect unsupervised fit.
    Z = t.fit_transform(docs, np.zeros(len(docs)), reference_matrix=x)
    assert Z.shape == (24, 4)
    assert t.n_iter_ == 3 and t.stop_reason_ == "completed"
    assert [r.step for r in t.history_] == [0, 1, 2, 3]
    assert len(t.history_[0].questions) == 0
    assert all(len(r.questions) <= 2 for r in t.history_)
    assert len(IdentityEmbedder.fits) == len(Groups.fits) == 4
    assert len(set(map(id, IdentityEmbedder.fits))) == 4
    assert len(set(map(id, Groups.fits))) == 4
    assert not hasattr(t.embedder, "fitted_") and not hasattr(t.clusterer, "labels_")
    assert all(c.min_cluster_size == 5 for c in Groups.fits)
    for round_ in t.history_[1:]:
        assert round_.screening_indices and round_.prompt_indices
        assert not set(round_.screening_indices) & set(round_.prompt_indices)
        assert round_.embedding.shape == (24, 3)
    assert len(set(p for text, qs in FakeDecision.calls for p in [(text, q) for q in qs])) == sum(
        len(qs) for _, qs in FakeDecision.calls
    )
    n_generated = len(generated)
    n_fit = len(Groups.fits)
    n_calls = len(FakeDecision.calls)
    np.testing.assert_allclose(t.transform(iter(docs)), Z)
    assert len(FakeDecision.calls) == n_calls
    assert t.transform(["topic0 unseen"]).shape == (1, 4)
    assert len(generated) == n_generated and len(Groups.fits) == n_fit
    assert len(t.get_feature_names_out()) == Z.shape[1]


def test_no_update_preserves_baseline_diagnostics(tmp_path):
    x = np.repeat(np.eye(3), 8, axis=0)
    t = IterativeSemanticFeatureDiscovery(
        embedder=IdentityEmbedder(), clusterer=Groups(), reference_components=None,
        question_generator=lambda *a, **kw: [], cache_path=tmp_path / "scores.sqlite",
        within_limit=0,
    )
    with pytest.raises(ValueError, match="No semantic update"):
        t.fit(["text"] * len(x), reference_matrix=x)
    assert t.n_iter_ == 0 and len(t.history_) == 1
    with pytest.raises(NotFittedError):
        t.transform(["text"])


def test_rank_can_keep_a_question_that_only_splits_a_subgroup():
    from semantic_feature_discovery.ranking import rank_features

    yes = np.array([.1, .1, .8, .8, .1, .1, .8, .8])
    scores = np.stack((yes, .95 - yes, np.full(len(yes), .05)), axis=-1)[:, None, :]
    parent = np.repeat([0, 1], 4)
    assert rank_features(scores, parent) == []
    ranked = rank_features(scores, parent, contrasts=[np.array([0, 0, 1, 1, -1, -1, -1, -1])])
    assert ranked[0][0] == 0 and ranked[0][1] == pytest.approx(1)


def test_supervised_rounds_use_labels_and_a_permanent_screen(tmp_path):
    FakeDecision.calls.clear()
    docs = [f"topic{c} message {i}" for c in range(3) for i in range(8)]
    y = np.repeat(["first", "second", "third"], 8)
    x = np.repeat(np.eye(3), 8, axis=0)
    modes = []

    def generator(examples, *, mode, limit):
        modes.append(mode)
        assert {e["label"] for e in examples} <= set(y)
        assert len({e["label"] for e in examples}) == 2
        assert {"typical", "hard"} <= {e["role"] for e in examples}
        return BANK

    t = clone(IterativeSemanticFeatureDiscovery(
        embedder=IdentityEmbedder(), clusterer=Groups(), supervision="supervised",
        cv_folds=4, n_iter=3, question_cap=2, reference_components=None,
        question_generator=generator, backend_factory=FakeDecision,
        cache_path=tmp_path / "supervised.sqlite",
    ))
    with pytest.raises(ValueError, match="requires one class label"):
        t.fit(docs, reference_matrix=x)
    z = t.fit_transform(docs, y, reference_matrix=x)
    assert t.n_iter_ == 3 and z.shape == (24, 4)
    assert set(modes) == {"supervised"}
    np.testing.assert_array_equal(t.classes_, np.unique(y))
    screen = t.history_[1].screening_indices
    assert len(screen) == 6
    for step in t.history_[1:]:
        assert step.screening_indices == screen
        assert not set(step.prompt_indices).intersection(screen)
        assert step.class_pairs
    calls = len(FakeDecision.calls)
    held = t.transform_rounds(["topic0 new", "topic2 new"])
    assert len(held) == 3 and held[3].shape == (2, 4)
    assert len(FakeDecision.calls) == calls + 2
    np.testing.assert_allclose(held[3], t.transform(["topic0 new", "topic2 new"]))
    np.testing.assert_allclose(t.transform_rounds(docs, allow_requests=False)[3], z)


def test_confusion_pairs_prioritize_errors_over_geometry(monkeypatch):
    from semantic_feature_discovery import supervision

    y = np.repeat(np.arange(3), 4)
    predicted = np.repeat([2, 1, 0], 4)
    monkeypatch.setattr(supervision, "oof_class_probabilities",
                        lambda *a, **k: (np.arange(3), np.eye(3)[predicted]))
    x = y[:, None].astype(float)
    plan, = supervision.class_comparisons(
        x, None, x, y, y, np.array(["A", "B", "C"]), np.arange(len(y)),
        limit=1, per_role=1, folds=2, seed=42,
    )
    assert plan["class_names"] == ["A", "C"]
    assert plan["oof_confusion"] == 1.0


def test_supervised_ranking_adds_complementary_question_and_skips_duplicate():
    from semantic_feature_discovery.supervision import rank_supervised_questions

    y = np.repeat([0, 1, 2], 4)
    # Constant yes; the assessability of the first two duplicate blocks
    # discriminates class 0. The third block adds class 1 information.
    a = np.stack([np.where(y == c, .95, .3) for c in (0, 0, 1)], axis=1)
    scores = np.stack([np.full_like(a, .1), a - .1, 1 - a], axis=2)
    ranked = rank_supervised_questions(scores, y, cap=3, min_evidence=.4, redundancy=.15)
    assert {i for i, _ in ranked} in ({0, 2}, {1, 2})


def test_explicit_openai_key_reaches_generation_and_scoring_without_logging(monkeypatch, tmp_path):
    from semantic_feature_discovery import iterative, models
    from sklearn.pipeline import make_pipeline

    key = "private-mock-key-for-test"
    opened = []

    class MockClient:
        def __init__(self, *, api_key, **kwargs):
            opened.append((api_key, kwargs["timeout"]))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            pass

    monkeypatch.setenv("OPENAI_API_KEY", "different-environment-key")
    monkeypatch.setattr(iterative, "OpenAI", MockClient)
    monkeypatch.setattr(models, "OpenAI", MockClient)
    monkeypatch.setattr(iterative, "generate_questions", lambda *a, **kw: BANK)
    monkeypatch.setattr(models, "_score_one",
                        lambda client, text, questions, **kw: FakeDecision().score_document(text, questions))
    docs = [f"topic{c} message {i}" for c in range(3) for i in range(8)]
    x = np.repeat(np.eye(3), 8, axis=0)
    transformer = IterativeSemanticFeatureDiscovery(
        embedder=IdentityEmbedder(), clusterer=Groups(), n_iter=1, question_cap=2,
        reference_components=None, within_limit=0, question_cache_dir=tmp_path / "questions",
        cache_path=tmp_path / "score.sqlite", api_key=key,
    )
    t = clone(transformer)
    assert key not in repr(t)
    assert key not in repr(t.get_params())
    assert key not in repr(make_pipeline(t))
    assert key not in t._repr_html_()
    assert t.fit_transform(docs, reference_matrix=x).shape == (24, 4)
    assert {timeout for _, timeout in opened} == {90, 120}
    assert {value for value, _ in opened} == {key}
    cache_files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert cache_files and all(key.encode() not in p.read_bytes() for p in cache_files)
    count = len(opened)
    cached = clone(t).set_params(api_key=None, allow_requests=False)
    assert cached.fit_transform(docs, reference_matrix=x).shape == (24, 4)
    assert len(opened) == count
