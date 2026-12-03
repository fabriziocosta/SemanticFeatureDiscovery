"""Replaceable embedding and clustering adapters for the notebook workflow."""
from dataclasses import dataclass

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # Keep the core package usable without notebook extras.
    def tqdm(iterable, **kwargs):
        return iterable
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def imste_layout(X, *, n_components, n_epochs, seed):
    """Current default layout in the cached vector or decision feature space."""
    from imste import IteratedMinimumSpanningTreeEmbedder

    return IteratedMinimumSpanningTreeEmbedder(
        n_components=n_components, n_epochs=n_epochs, n_msts=3,
        metric="euclidean", mst_method="famst", mst_neighbors=min(15, len(X) - 1),
        gravity_strength=0.0, mean_shift_iterations=0, random_state=seed, verbose=True,
    ).fit_transform(X)


@dataclass
class ClusterCandidate:
    radius: float
    labels: np.ndarray
    clusters: int
    coverage: float
    silhouette: float
    merit: float


def dbscan_search(X, *, min_samples, eps, quantiles, seed):
    """Return (selected, diagnostics); switch the adapter to try another clustering method."""
    if eps is not None and eps <= 0:
        raise ValueError("EPS must be positive.")
    dists = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
    radii = [float(eps)] if eps is not None else np.unique(np.quantile(dists, quantiles))
    rng = np.random.default_rng(seed)
    rows = []
    for radius in tqdm(radii, desc="DBSCAN radius sweep", unit="radius"):
        if radius <= 0:
            continue
        labels = DBSCAN(eps=float(radius), min_samples=min_samples, n_jobs=-1).fit_predict(X)
        ids = np.flatnonzero(labels >= 0)
        k = len(np.unique(labels[ids]))
        coverage = len(ids) / len(labels)
        sample = rng.choice(ids, min(2000, len(ids)), replace=False)
        sample_k = len(np.unique(labels[sample]))
        sil = (float(silhouette_score(X[sample], labels[sample]))
               if 2 <= sample_k < len(sample) else float("nan"))
        merit = sil - (1 - coverage) if k >= 2 and coverage >= 0.25 else float("nan")
        rows.append(ClusterCandidate(float(radius), labels, k, coverage, sil, merit))
    valid = [row for row in rows if np.isfinite(row.merit)]
    if not valid and eps is None:
        raise RuntimeError("No usable radius in the sweep. Adjust EPS_QUANTILES, MIN_SAMPLES or set EPS.")
    return (max(valid, key=lambda row: row.merit) if eps is None else rows[0]), rows
