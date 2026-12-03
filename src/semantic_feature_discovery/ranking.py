"""Simple development-set ranking for the first supervised prototype."""
import numpy as np


def rank_features(scores, labels, *, cap=100, min_evidence=0.4, redundancy=0.15):
    """Rank by class separation × evidence coverage, penalising redundancy."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if (scores.ndim != 3 or scores.shape[2] != 3 or len(labels) != len(scores)
            or cap < 1 or not 0 <= min_evidence <= 1 or redundancy < 0):
        raise ValueError("Invalid scores, labels or feature ranking options.")
    assessable = np.isfinite(scores).all(axis=2) & (scores[:, :, 2] < 0.5)
    groups = [labels == name for name in np.unique(labels)]
    eligible = []
    for j in range(scores.shape[1]):
        mask = assessable[:, j]
        values = scores[mask, j, 0]
        if not len(values) or mask.mean() < min_evidence:
            continue
        variance = np.sum((values - values.mean()) ** 2)
        counts = [int((mask & group).sum()) for group in groups]
        if variance <= 1e-12 or sum(n >= 2 for n in counts) < 2:
            continue
        between = sum(n * (scores[mask & g, j, 0].mean() - values.mean()) ** 2
                      for n, g in zip(counts, groups) if n)
        utility = mask.mean() * between / variance
        eligible.append((j, float(utility)))

    def correlation(i, j):
        valid = assessable[:, i] & assessable[:, j]
        if valid.sum() < 3:
            return 0.0
        a, b = scores[valid, i, 0], scores[valid, j, 0]
        if a.std() < 1e-8 or b.std() < 1e-8:
            return 0.0
        return abs(np.corrcoef(a, b)[0, 1])

    kept = []
    while eligible and len(kept) < cap:
        candidate = max(eligible, key=lambda pair: pair[1] - redundancy * max(
            (correlation(pair[0], i) for i, _ in kept), default=0
        ))
        j, utility = candidate
        value = utility - redundancy * max((correlation(j, i) for i, _ in kept), default=0)
        if value <= 0:
            break
        kept.append((j, float(value)))
        eligible.remove(candidate)
    return kept
