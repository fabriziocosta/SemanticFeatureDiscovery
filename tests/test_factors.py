import numpy as np

from semantic_feature_discovery.features import embedding_input, factorize_scores, feature_matrix


def test_applicability_distinguishes_identical_products():
    scores = [[[0.15, 0.05, 0.8], [0, 0, 1]],
              [[0.15, 0.85, 0], [np.nan, np.nan, np.nan]]]
    a, c, product = factorize_scores(scores)
    np.testing.assert_allclose(a, [[0.2, 0], [1, np.nan]])
    np.testing.assert_allclose(c, [[0.75, np.nan], [0.15, np.nan]])
    np.testing.assert_allclose(product, [[0.15, 0], [0.15, np.nan]])
    np.testing.assert_allclose(feature_matrix(scores),
                               [[0.2, 0.15, 0, 0], [1, 0.15, np.nan, np.nan]])


def test_imputation_only_changes_layout_input():
    x = np.array([[0, np.nan, 1], [1, 3, 1], [np.nan, 5, 1]])
    y, cols = embedding_input(x)
    np.testing.assert_array_equal(cols, [0, 1])
    np.testing.assert_allclose(y, [[0, 4], [1, 3], [0.5, 5]])
    assert np.isnan(x[0, 1])


def test_generic_backend_is_swappable_and_cache_is_backend_specific(tmp_path):
    import pytest
    from semantic_feature_discovery.models import Question, score_with_backend

    class Stub:
        def __init__(self, label, result):
            self.cache_identity = ("stub", label, "v1")
            self.result = result
            self.calls = 0

        def score_document(self, text, questions):
            self.calls += 1
            return [self.result] * len(questions)

    q = [Question("Is there a question?", "Check for a question.")]
    cache = tmp_path / "scores.sqlite"
    a = Stub("a", [0.1, 0.2, 0.7])
    b = Stub("b", [0.6, 0.2, 0.2])
    np.testing.assert_allclose(score_with_backend(a, ["Post."], q, cache_path=cache),
                               [[[0.1, 0.2, 0.7]]])
    np.testing.assert_allclose(score_with_backend(a, ["Post."], q, cache_path=cache,
                                                 allow_requests=False), [[[0.1, 0.2, 0.7]]])
    with pytest.raises(RuntimeError, match="Cache misses"):
        score_with_backend(b, ["Post."], q, cache_path=cache, allow_requests=False)
    np.testing.assert_allclose(score_with_backend(b, ["Post."], q, cache_path=cache),
                               [[[0.6, 0.2, 0.2]]])
    assert a.calls == b.calls == 1



def test_empty_input_still_has_two_columns_per_question():
    assert feature_matrix(np.empty((0, 4, 3))).shape == (0, 8)


def test_cold_cache_deduplicates_clipped_inputs_and_fans_out(tmp_path):
    from semantic_feature_discovery.models import Question, score_with_backend

    class Stub:
        cache_identity = ("dedup", "v1")

        def __init__(self):
            self.calls = []

        def score_document(self, text, questions):
            self.calls.append((text, tuple(q.id for q in questions)))
            return [None if text == "other" else [.75, .2, .05] for _ in questions]

    bank = (Question("Does it ask for advice?", "Look for a request."),
            Question("Does it name a city?", "Look for a city name."))
    path = tmp_path / "scores.sqlite"
    backend = Stub()
    # Seed a partial hit before scoring a mixture of duplicates, blanks and refusals.
    score_with_backend(backend, ["hello"], bank[:1], cache_path=path, max_chars=5)
    backend.calls.clear()
    docs = ["hello first", "other one", "hello second", "   ", "other two", "hello"]
    progress = []
    got = score_with_backend(
        backend, iter(docs), bank, cache_path=path, max_chars=5, workers=4,
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    assert sorted(backend.calls) == [
        ("hello", (bank[1].id,)), ("other", (bank[0].id, bank[1].id)),
    ]
    assert got.shape == (6, 2, 3)
    np.testing.assert_allclose(got[[0, 2, 5]], np.broadcast_to([.75, .2, .05], (3, 2, 3)))
    assert np.isnan(got[[1, 4]]).all()
    np.testing.assert_allclose(got[3], [[0, 0, 1], [0, 0, 1]])
    assert [total for _, total in progress] == [len(docs)] * 3
    assert [done for done, _ in progress] == [1, 4, 6]
    np.testing.assert_allclose(
        score_with_backend(backend, docs, bank, cache_path=path, max_chars=5, allow_requests=False),
        got,
    )
    assert len(backend.calls) == 2
