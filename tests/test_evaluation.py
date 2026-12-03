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
