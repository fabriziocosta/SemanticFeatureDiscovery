"""Metrics for comparing a discovered partition to known classes."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, homogeneity_score


def partition_metrics(y_true, cluster_labels):
    """Report exact agreement and split-tolerant class purity.

    Homogeneity ignores unassigned rows (negative cluster labels). It is
    undefined without assigned rows. ARI groups all unassigned rows as one
    label; coverage and the cluster count provide context for fragmentation
    and selective assignment.
    """
    targets, labels = np.asarray(y_true), np.asarray(cluster_labels)
    if targets.ndim != 1 or labels.shape != targets.shape or not len(targets):
        raise ValueError("Pass aligned, nonempty one-dimensional target and cluster labels.")
    assigned = labels >= 0
    count = int(assigned.sum())
    return {
        "ari_all": float(adjusted_rand_score(targets, np.where(assigned, labels, -1))),
        "homogeneity_assigned": (
            float(np.clip(homogeneity_score(targets[assigned], labels[assigned]), 0, 1))
            if count else None
        ),
        "coverage": count / len(labels),
        "n_assigned": count,
        "n_clusters": int(np.unique(labels[assigned]).size),
    }


def pairwise_class_separation(y_true, scores, *, min_per_class=2):
    """Report empirical AUROC for each pair of classes on one score channel.

    The score is oriented toward the class whose rows tend to score higher, so
    ties/no ordering give 0.5 and perfect separation gives 1. Missing scores
    are excluded, but the denominators and finite counts are reported. No
    model is fitted and direction/pair selection is descriptive.
    """
    from itertools import combinations

    from scipy.stats import rankdata

    y = np.asarray(y_true)
    values = np.asarray(scores, dtype=float)
    if y.ndim != 1 or values.shape != y.shape or not len(y):
        raise ValueError("Pass aligned, nonempty one-dimensional labels and scores.")
    if min_per_class < 1:
        raise ValueError("min_per_class must be positive.")
    names, codes = np.unique(y, return_inverse=True)
    raw = [values[codes == i] for i in range(len(names))]
    valid = [v[np.isfinite(v)] for v in raw]
    pairs = []
    for ia, ib in combinations(range(len(names)), 2):
        a, b = valid[ia], valid[ib]
        auc = higher = None
        if min(len(a), len(b)) >= min_per_class:
            r = rankdata(np.concatenate((a, b)), method="average")
            # Probability that a draw from class A outscores B, with half credit for ties.
            a_over_b = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
            auc = float(max(a_over_b, 1 - a_over_b))
            if a_over_b != 0.5:
                higher = str(names[ia] if a_over_b > 0.5 else names[ib])
        pairs.append({
            "class_a": str(names[ia]), "class_b": str(names[ib]), "auc": auc,
            "higher_score_class": higher, "scored_a": len(a), "scored_b": len(b),
            "total_a": len(raw[ia]), "total_b": len(raw[ib]),
        })
    return pairs
