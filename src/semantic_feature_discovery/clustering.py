"""Training-only reference layout and clustering; no invented predict method."""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_array

from .embedding import imste_layout
from .progress import progress_bar


class ClusterDiscovery(BaseEstimator):
    """Fit a reference geometry and cluster the training rows.

    Nonempty rows are clustered; empty rows remain -1 with a missing layout.
    Pass sklearn-compatible embedder/clusterer instances to override defaults.
    """

    def __init__(self, *, reference_components=50, n_components=3, n_epochs=60,
                 embedder=None, clusterer=None, min_cluster_size=60, min_samples=12,
                 cluster_selection_method="eom", random_state=42, normalize_reference=True,
                 verbose=False):
        self.reference_components = reference_components
        self.n_components = n_components
        self.n_epochs = n_epochs
        self.embedder = embedder
        self.clusterer = clusterer
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_method = cluster_selection_method
        self.random_state = random_state
        self.normalize_reference = normalize_reference
        self.verbose = verbose

    def fit(self, X, y=None):
        X = check_array(X, accept_sparse="csr", dtype=(np.float32, np.float64))
        nonempty = (np.asarray(X.getnnz(axis=1)).ravel() > 0 if sparse.issparse(X)
                    else np.any(X != 0, axis=1))
        n_rows = int(nonempty.sum())
        if n_rows < 3:
            raise ValueError("Cluster discovery needs at least three nonempty rows.")
        progress = progress_bar(total=3, desc="Cluster discovery", unit="stage", enabled=self.verbose)
        progress.set_postfix_str("reference")
        data = X[nonempty]
        reducer = None
        if self.reference_components is not None and data.shape[1] > 1:
            if self.reference_components < 1:
                raise ValueError("reference_components must be positive or None.")
            width = min(self.reference_components, data.shape[1] - 1, n_rows - 1)
            reducer = TruncatedSVD(n_components=width, random_state=self.random_state)
            data = reducer.fit_transform(data)
        if sparse.issparse(data):
            if data.shape[1] > 1:
                raise ValueError("Set reference_components before clustering sparse data.")
            data = data.toarray()
        if self.normalize_reference:
            data = normalize(data)
        progress.update()
        progress.set_postfix_str("embedding")
        embedder = clone(self.embedder) if self.embedder is not None else None
        if embedder is None:
            coordinates = imste_layout(data, n_components=self.n_components,
                                       n_epochs=self.n_epochs, seed=self.random_state,
                                       verbose=self.verbose)
        else:
            coordinates = embedder.fit_transform(data)
        coordinates = check_array(coordinates)
        progress.update()
        progress.set_postfix_str("clustering")
        clusterer = (clone(self.clusterer) if self.clusterer is not None else HDBSCAN(
            min_cluster_size=self.min_cluster_size, min_samples=self.min_samples,
            cluster_selection_method=self.cluster_selection_method, n_jobs=-1, copy=True,
        ))
        labels = np.asarray(clusterer.fit_predict(coordinates), dtype=int)
        progress.update()
        progress.close()
        if labels.shape != (n_rows,):
            raise ValueError("Clusterer must return one label per input row.")
        labels = np.maximum(labels, -1)
        self.labels_ = np.full(len(nonempty), -1, dtype=int)
        self.labels_[nonempty] = labels
        self.embedding_ = np.full((len(nonempty), coordinates.shape[1]), np.nan)
        self.embedding_[nonempty] = coordinates
        self.reference_ = np.zeros((len(nonempty), data.shape[1]), dtype=data.dtype)
        self.reference_[nonempty] = data
        self.valid_mask_ = nonempty
        self.probabilities_ = np.full(len(nonempty), np.nan)
        if hasattr(clusterer, "probabilities_"):
            self.probabilities_[nonempty] = clusterer.probabilities_
        self.reducer_, self.embedder_, self.clusterer_ = reducer, embedder, clusterer
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_
