"""Simple development-set ranking for the first supervised prototype."""
from functools import lru_cache

import numpy as np


def rank_features(scores, labels, *, cap=100, min_evidence=0.4, redundancy=0.15, contrasts=None):
    """Rank by separation × evidence coverage, penalising redundancy.

    Optional contrasts contain per-row local labels; -1 excludes a row. Use
    the best replicated contrast rather than drowning local signals in all
    other documents. By default use the supplied labels as a single contrast.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if (scores.ndim != 3 or scores.shape[2] != 3 or len(labels) != len(scores)
            or cap < 1 or not 0 <= min_evidence <= 1 or redundancy < 0):
        raise ValueError("Invalid scores, labels or feature ranking options.")
    assessable = np.isfinite(scores).all(axis=2) & (scores[:, :, 2] < 0.5)
    contrast_labels = [labels] if contrasts is None else [np.asarray(c) for c in contrasts]
    if any(c.shape != (len(labels),) for c in contrast_labels):
        raise ValueError("Contrast labels must align with scoring rows.")
    partitions = []
    for contrast in contrast_labels:
        scope = np.ones(len(labels), dtype=bool) if contrasts is None else contrast >= 0
        partitions.append((int(scope.sum()), scope,
                           [contrast == v for v in np.unique(contrast[scope])]))
    eligible = []
    for j in range(scores.shape[1]):
        best = 0.0
        for size, scope, groups in partitions:
            mask = assessable[:, j] & scope
            n = int(mask.sum())
            if not n or n / size < min_evidence:
                continue
            values = scores[mask, j, 0]
            mean = values.mean()
            variance = np.sum((values - mean) ** 2)
            counts = [int((mask & group).sum()) for group in groups]
            if variance <= 1e-12 or sum(n >= 2 for n in counts) < 2:
                continue
            between = sum(n_g * (scores[mask & g, j, 0].mean() - mean) ** 2
                          for n_g, g in zip(counts, groups) if n_g)
            best = max(best, n / size * between / variance)
        if best > 0:
            eligible.append((j, float(best)))

    @lru_cache(maxsize=None)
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
