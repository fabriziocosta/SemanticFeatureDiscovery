import numpy as np

from semantic_feature_discovery.features import embedding_input, factorize_scores, feature_matrix


def test_product_and_two_channels_preserve_expected_distinction():
    scores = [[[0.15, 0.05, 0.8], [0, 0, 1]],
              [[0.15, 0.85, 0], [np.nan, np.nan, np.nan]]]
    a, c, product = factorize_scores(scores)
    np.testing.assert_allclose(a, [[0.2, 0], [1, np.nan]])
    np.testing.assert_allclose(c, [[0.75, np.nan], [0.15, np.nan]])
    np.testing.assert_allclose(product, [[0.15, 0], [0.15, np.nan]])
    np.testing.assert_allclose(feature_matrix(scores, "applicability_product"),
                               [[0.2, 0.15, 0, 0], [1, 0.15, np.nan, np.nan]])


def test_imputation_only_changes_layout_input():
    x = np.array([[0, np.nan, 1], [1, 3, 1], [np.nan, 5, 1]])
    y, cols = embedding_input(x)
    np.testing.assert_array_equal(cols, [0, 1])
    np.testing.assert_allclose(y, [[0, 4], [1, 3], [0.5, 5]])
    assert np.isnan(x[0, 1])
