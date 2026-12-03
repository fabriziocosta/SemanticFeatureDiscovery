import pytest

from semantic_feature_discovery.evaluation import partition_metrics


def test_homogeneity_rewards_pure_refinement_while_ari_penalizes_it():
    targets = [0, 0, 0, 0, 1, 1, 1, 1]
    exact = partition_metrics(targets, targets)
    split = partition_metrics(targets, [0, 0, 1, 1, 2, 2, 3, 3])
    mixed = partition_metrics(targets, [0, 0, 1, 1, 0, 0, 1, 1])
    assert split["homogeneity_assigned"] == exact["homogeneity_assigned"] == 1.0
    assert split["ari_all"] < exact["ari_all"]
    assert split["coverage"] == 1.0 and split["n_clusters"] == 4
    assert mixed["homogeneity_assigned"] == 0.0


def test_noise_is_excluded_from_homogeneity_but_kept_in_coverage_and_ari():
    targets = ["a", "a", "b", "b"]
    report = partition_metrics(targets, [0, -1, 1, -1])
    assert report["homogeneity_assigned"] == pytest.approx(1.0)
    assert report["coverage"] == 0.5 and report["n_assigned"] == 2
    assert report["ari_all"] < 1.0
    none = partition_metrics(targets, [-1] * len(targets))
    assert none["homogeneity_assigned"] is None
    assert none["coverage"] == 0 and none["n_clusters"] == 0


def test_pairwise_auc_preserves_direction_and_support_with_missing_scores():
    from semantic_feature_discovery.evaluation import pairwise_class_separation

    rows = pairwise_class_separation(
        ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
        [0.7, 0.8, float("nan"), 0.1, 0.2, 0.3, 0.9, 0.95, 1.0],
    )
    ab, ac, bc = rows
    assert ab["auc"] == ac["auc"] == bc["auc"] == 1.0
    assert ab["higher_score_class"] == "a"
    assert ac["higher_score_class"] == bc["higher_score_class"] == "c"
    assert ab["scored_a"] == 2 and ab["total_a"] == 3


def test_pairwise_auc_counts_ties_and_omits_undersupported_pairs():
    from semantic_feature_discovery.evaluation import pairwise_class_separation

    ab, ac, bc = pairwise_class_separation(
        ["a", "a", "b", "b", "c", "c"], [0.3, 0.3, 0.3, 0.3, 1, float("nan")],
    )
    assert ab["auc"] == 0.5 and ab["higher_score_class"] is None
    assert ac["auc"] is None and bc["auc"] is None
    assert ac["scored_b"] == 1 and ac["total_b"] == 2


def test_pair_auc_is_rank_probability_with_half_credit_for_ties():
    from semantic_feature_discovery.evaluation import pairwise_class_separation

    pair, = pairwise_class_separation([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.7])
    assert pair["auc"] == pytest.approx(0.875)
    assert pair["higher_score_class"] == "1"


def test_class_vs_rest_uses_one_direction_across_all_other_classes():
    from semantic_feature_discovery.evaluation import class_vs_rest_separation, pairwise_class_separation

    # B perfectly separates from A and C in opposite directions. It is
    # not identifiable by consistently high (or consistently low) scores.
    pairs = pairwise_class_separation(
        ["a", "a", "b", "b", "c", "c"], [0.1, 0.2, 0.4, 0.5, 0.8, 0.9]
    )
    report = class_vs_rest_separation(pairs)
    assert report["a"] == {"auc": 1.0, "direction": "lower", "scored": 2, "total": 2}
    assert report["b"]["auc"] == 0.5 and report["b"]["direction"] is None
    assert report["c"]["auc"] == 1.0 and report["c"]["direction"] == "higher"


def test_class_vs_rest_weights_rivals_equally_and_requires_valid_comparisons():
    from semantic_feature_discovery.evaluation import class_vs_rest_separation, pairwise_class_separation

    labels = ["a"] * 2 + ["b"] * 20 + ["c"] * 2
    scores = [0.5] * 2 + [0.1] * 20 + [0.5] * 2
    report = class_vs_rest_separation(pairwise_class_separation(labels, scores))
    assert report["a"]["auc"] == 0.75  # Mean of 1 vs B and 0.5 vs C, not pooled.
    scores[-1] = float("nan")
    assert all(r["auc"] is None for r in
               class_vs_rest_separation(pairwise_class_separation(labels, scores)).values())
    assert class_vs_rest_separation([]) == {}
