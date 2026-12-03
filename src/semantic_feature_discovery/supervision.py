"""Class-conditioned prompt sampling and fixed-screen question selection."""
from itertools import combinations

import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_array

from .features import feature_matrix


def probe_matrices(lexical, semantic, train, evaluate):
    """Append median-imputed question columns to the sparse lexical matrix."""
    left = [lexical[i] for i in (train, evaluate)]
    if semantic is None:
        return left
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    right = [imputer.fit_transform(semantic[train]), imputer.transform(semantic[evaluate])]
    return [sparse.hstack((sparse.csr_matrix(a), sparse.csr_matrix(b)), format="csr")
            for a, b in zip(left, right)]


def oof_class_probabilities(lexical, semantic, labels, prompt, *, classifier=None, folds=5, seed=42):
    """Cross-fit using prompt-pool labels only, not screening or test rows."""
    y = labels[prompt]
    classes, sizes = np.unique(y, return_counts=True)
    splitter = StratifiedKFold(n_splits=min(folds, int(sizes.min())), shuffle=True,
                              random_state=seed)
    probabilities = np.zeros((len(prompt), len(classes)))
    prototype = classifier if classifier is not None else RandomForestClassifier(
        n_estimators=150, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1,
    )
    for a, b in splitter.split(prompt, y):
        train, evaluate = probe_matrices(lexical, semantic, prompt[a], prompt[b])
        model = clone(prototype).fit(train, y[a])
        column = np.searchsorted(classes, model.classes_)
        probabilities[np.ix_(b, column)] = model.predict_proba(evaluate)
    return classes, probabilities


def class_comparisons(lexical, semantic, reference, clusters, labels, class_names, prompt, *,
                      limit, per_role, folds, seed, classifier=None):
    """Rank class pairs by balanced OOF confusion, breaking ties by geometry."""
    if not limit:
        return []
    classes, probs = oof_class_probabilities(lexical, semantic, labels, prompt,
                                            classifier=classifier, folds=folds, seed=seed)
    y = labels[prompt]
    pred = classes[np.argmax(probs, axis=1)]
    groups = [np.flatnonzero(y == k) for k in classes]
    centers = [reference[prompt[g]].mean(axis=0) for g in groups]
    pairs = []
    for a, b in combinations(range(len(classes)), 2):
        confusion = 0.5 * (np.mean(pred[groups[a]] == classes[b])
                           + np.mean(pred[groups[b]] == classes[a]))
        distance = np.linalg.norm(centers[a] - centers[b])
        pairs.append((-float(confusion), float(distance), a, b))
    plans = []
    for neg_confusion, _, a, b in sorted(pairs)[:limit]:
        examples = []
        for own, other in ((a, b), (b, a)):
            g = groups[own]
            rows = prompt[g]
            margin = probs[g, own] - probs[g, other]
            hard = np.lexsort((rows, margin, pred[g] != classes[other]))
            near_center = np.linalg.norm(reference[rows] - centers[own], axis=1)
            typical = np.lexsort((rows, near_center, pred[g] != classes[own]))
            picked = []

            def pick(order, role):
                take = 0
                for idx in order:
                    row = int(rows[idx])
                    if row not in picked:
                        picked.append(row)
                        take += 1
                        examples.append({"id": f"row-{row}", "label": str(class_names[classes[own]]),
                                         "role": role})
                    if take == per_role:
                        break

            pick(hard[:max(1, min(per_role, len(g) // 2))], "hard")
            pick(typical, "typical")
            if picked and len(picked) < len(rows):
                d = np.linalg.norm(reference[rows, None, :] - reference[picked][None, :, :], axis=-1)
                # Prefer underrepresented HDBSCAN groups without excluding noise.
                repeated = np.isin(clusters[rows], clusters[picked]) | (clusters[rows] < 0)
                pick(np.lexsort((rows, -d.min(axis=1), repeated)), "diverse")
        plans.append({"mode": "supervised", "class_ids": [int(classes[a]), int(classes[b])],
                      "class_names": [str(class_names[classes[a]]), str(class_names[classes[b]])],
                      "oof_confusion": -neg_confusion, "examples": examples})
    return plans


def validate_labels(y, n):
    """Encode one categorical label per row; support strings and sparse integer IDs."""
    from sklearn.utils.multiclass import check_classification_targets
    if y is None:
        raise ValueError("supervision='supervised' requires one class label per document in y.")
    y = check_array(y, ensure_2d=False, dtype=None)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("Provide one class label per document in y.")
    if y.dtype.kind == "O" and any(v is None for v in y):
        raise ValueError("Class labels cannot be missing.")
    check_classification_targets(y)
    names, codes = np.unique(y, return_inverse=True)
    if len(names) < 2:
        raise ValueError("Supervised discovery needs at least two classes.")
    return names, codes


def rank_supervised_questions(scores, labels, *, cap, min_evidence, redundancy):
    """Greedy class-balanced residual variance reduction for two-column blocks.

    Screening labels are one-hot outcomes. The weighted projection of their
    residuals onto each candidate block measures incremental in-screen utility,
    not held-out performance. Both columns enter and leave the bank together.
    """
    features = feature_matrix(scores)
    labels = np.asarray(labels)
    classes, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(classes) * counts[ids])
    root = np.sqrt(weights)[:, None]
    targets = np.eye(len(classes))[ids]
    targets = (targets - weights @ targets) * root
    total = float(np.sum(targets ** 2))
    if total <= 0:
        return []

    # Low applicability may itself distinguish classes. Count a real
    # insufficient-evidence distribution as observed, unlike a refusal.
    eligible = np.flatnonzero(np.isfinite(scores).all(axis=2).mean(axis=0) >= min_evidence)
    if not len(eligible):
        return []
    finite = np.isfinite(features)
    sums = np.where(finite, features, 0).sum(axis=0)
    observed = finite.sum(axis=0)
    means = np.divide(sums, observed, out=np.zeros(features.shape[1]), where=observed > 0)
    data = np.where(finite, features, means)
    data = (data - weights @ data) * root
    norms = np.linalg.norm(data, axis=0)
    data = np.divide(data, norms, out=np.zeros_like(data), where=norms > 1e-8)
    original = np.linalg.norm(data.reshape(len(labels), -1, 2), axis=(0, 2))
    remaining = list(eligible)
    kept = []
    while remaining and len(kept) < cap:
        best_value, best_basis, best_at = 1e-8, None, None
        for j in remaining:
            block = data[:, 2*j:2*j+2]
            u, singular, _ = np.linalg.svd(block, full_matrices=False)
            basis = u[:, singular > 1e-6]
            if not basis.size:
                continue
            overlap = 1 - min(1.0, np.linalg.norm(block) / original[j])
            gain = float(np.sum((basis.T @ targets) ** 2)) / total
            value = gain * (1 - min(1.0, redundancy * overlap))
            if value > best_value:
                best_value, best_basis, best_at = value, basis, j
        if best_at is None:
            break
        kept.append((int(best_at), best_value))
        remaining.remove(best_at)
        data -= best_basis @ (best_basis.T @ data)
        targets -= best_basis @ (best_basis.T @ targets)
    return kept
