"""Represent a three-way decision as applicability and conditional support."""

import numpy as np


def factorize_scores(scores):
    """Return (applicability, conditional_yes, product) from yes/no/unknown.

    Applicability here means assessability from the supplied evidence. Where
    applicability is zero, conditional yes is undefined and product is zero.
    Refusals (missing distributions) stay missing in every output.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim < 2 or scores.shape[-1] != 3:
        raise ValueError("Expected a final yes/no/insufficient_evidence axis of size 3.")
    valid = np.isfinite(scores).all(axis=-1)
    if np.any((scores[valid] < 0) | (scores[valid] > 1)):
        raise ValueError("Decision probabilities must be in [0, 1].")
    total = np.sum(scores, axis=-1)
    if not np.allclose(total[valid], 1, atol=0.01, rtol=0):
        raise ValueError("Finite decision probabilities must sum to one within rounding tolerance.")
    # Correct small API rounding errors before factoring the answer distribution.
    normalized = np.divide(scores, total[..., None], out=np.full_like(scores, np.nan),
                           where=valid[..., None])
    yes, no = normalized[..., 0], normalized[..., 1]
    applicability = np.clip(yes + no, 0, 1)
    conditional = np.divide(
        yes, yes + no, out=np.full_like(yes, np.nan), where=valid & ((yes + no) > 0)
    )
    product = np.where(valid, np.where(applicability > 0, applicability * conditional, 0), np.nan)
    return applicability, conditional, product


def feature_matrix(scores, mode="product"):
    """Return a 2-D embedding input before imputation.

    Two-channel features are interleaved per question. The applicability-
    conditional mode is included as an ablation, not recommended at low evidence.
    """
    applicability, conditional, product = factorize_scores(scores)
    if product.ndim != 2:
        raise ValueError("Expected document × question × answer scores.")
    if mode == "product":
        return product
    if mode == "applicability_product":
        second = product
    elif mode == "applicability_conditional":
        second = conditional
    else:
        raise ValueError(f"Unknown feature mode: {mode}")
    return np.stack((applicability, second), axis=-1).reshape(len(product), -1)


def embedding_input(matrix):
    """Median-impute missing values for layout only, dropping empty/flat columns."""
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2:
        raise ValueError("Expected a document × feature matrix.")
    finite = np.isfinite(x)
    cols = np.flatnonzero(finite.any(axis=0))
    if not cols.size:
        raise ValueError("No assessable feature columns.")
    reduced = x[:, cols].copy()
    medians = np.nanmedian(np.where(np.isfinite(reduced), reduced, np.nan), axis=0)
    reduced = np.where(np.isfinite(reduced), reduced, medians)
    varying = np.ptp(reduced, axis=0) > 1e-8
    if not varying.any():
        raise ValueError("No varying features after scoring.")
    return reduced[:, varying], cols[varying]
