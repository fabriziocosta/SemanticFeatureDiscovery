"""Replaceable embedding adapter for the notebook workflow."""


def imste_layout(X, *, n_components, n_epochs, seed, verbose=False):
    """Current default layout in the cached vector or decision feature space."""
    from imste import IteratedMinimumSpanningTreeEmbedder

    return IteratedMinimumSpanningTreeEmbedder(
        n_components=n_components, n_epochs=n_epochs, n_msts=3,
        metric="euclidean", mst_method="famst", mst_neighbors=min(15, len(X) - 1),
        gravity_strength=0.0, mean_shift_iterations=0, random_state=seed, verbose=verbose,
    ).fit_transform(X)
