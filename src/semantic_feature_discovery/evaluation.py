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
