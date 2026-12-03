"""Ranked IMSTE comparisons and document sampling, independent of the LLM."""
import re

import numpy as np
from sklearn.cluster import KMeans


def _ordered(values, ids):
    return np.lexsort((ids, values))


def ranked_edges(representatives, *, trees=3, seed=42):
    from imste import IteratedMinimumSpanningTreeEmbedder

    x = np.asarray(representatives, dtype=float)
    if len(x) < 2:
        return []
    if len(x) == 2:
        return [(0, 1, 1, float(np.linalg.norm(x[0] - x[1])))]
    estimator = IteratedMinimumSpanningTreeEmbedder(
        n_components=2, n_msts=min(trees, len(x) - 1), n_epochs=5,
        mst_method="prim", gravity_strength=0.0, mean_shift_iterations=0, random_state=seed,
    ).fit(x)
    edges = {}
    for edge, rank in zip(estimator.graph_edges_, estimator.graph_ranks_):
        a, b = sorted(map(int, edge))
        key = (a, b)
        edges[key] = min(int(rank), edges.get(key, int(rank)))
    if not edges:
        raise RuntimeError("IMSTE returned no edges between cluster representatives.")
    pairs = [(a, b, rank, float(np.linalg.norm(x[a] - x[b])))
             for (a, b), rank in edges.items()]
    return sorted(pairs, key=lambda row: (row[2], row[3], row[0], row[1]))


def sample_group(x, ids, group, own, other, *, per_role=2):
    """Sample typical, boundary, and diverse posts without duplicating IDs."""
    x, ids = np.asarray(x), np.asarray(ids)
    own_distance = np.linalg.norm(x - own, axis=1)
    gap = np.linalg.norm(x - other, axis=1) - own_distance
    picked, records = [], []

    def take(order, role, n):
        for i in order:
            if len(records) >= cap or n <= 0:
                break
            if i not in picked:
                picked.append(int(i))
                records.append({"id": str(ids[i]), "label": group, "role": role})
                n -= 1

    cap = min(len(ids), 3 * per_role)
    take(_ordered(own_distance, ids), "typical", per_role)
    take(_ordered(np.abs(gap), ids), "boundary", per_role)
    for _ in range(per_role):
        if len(records) >= cap:
            break
        spread = np.min(np.linalg.norm(x[:, None, :] - x[picked][None, :, :], axis=2), axis=1)
        take(_ordered(-spread, ids), "diverse", 1)
    return records


def plan_comparisons(ids, labels, reference, *, between_limit=5, within_limit=3,
                     within_min_size=60, per_role=2, seed=42):
    """Use cluster means for inter-cluster edges and reference subgroups locally."""
    ids, labels, x = np.asarray(ids), np.asarray(labels), np.asarray(reference)
    if (x.ndim != 2 or not (len(ids) == len(labels) == len(x)) or not len(x)
            or not np.isfinite(x).all() or len(set(ids)) != len(ids) or (labels < 0).any()
            or min(between_limit, within_limit) < 0 or per_role < 1 or within_min_size < 4):
        raise ValueError("Pass aligned, unique, inlier-only documents and valid budgets.")
    names = np.unique(labels)
    means = np.stack([x[labels == c].mean(axis=0) for c in names])
    plans = []
    if between_limit:
        for a, b, rank, distance in ranked_edges(means, seed=seed)[:between_limit]:
            pair = [int(names[a]), int(names[b])]
            packet = []
            for i, j in [(a, b), (b, a)]:
                sel = labels == names[i]
                packet += sample_group(x[sel], ids[sel], f"cluster_{names[i]}",
                                       means[i], means[j], per_role=per_role)
            plans.append(dict(mode="between_groups", cluster_ids=pair, mst_rank=rank,
                              distance=distance, examples=packet))

    for parent in sorted(names, key=lambda label: (-int((labels == label).sum()), int(label))):
        if sum(p["mode"] == "within_group" for p in plans) >= within_limit:
            break
        keep = labels == parent
        local, local_ids = x[keep], ids[keep]
        if len(local) < within_min_size:
            continue
        sub = KMeans(n_clusters=3, n_init=5, random_state=seed).fit_predict(local)
        eligible = [s for s in np.unique(sub) if (sub == s).sum() >= max(4, per_role)]
        if len(eligible) < 2:
            continue
        centers = np.stack([local[sub == s].mean(axis=0) for s in eligible])
        a, b, rank, distance = ranked_edges(centers, seed=seed)[0]
        packet = []
        for i, j in [(a, b), (b, a)]:
            sel = sub == eligible[i]
            packet += sample_group(local[sel], local_ids[sel], f"subgroup_{eligible[i]}",
                                   centers[i], centers[j], per_role=per_role)
        plans.append(dict(mode="within_group", cluster_ids=[int(parent)],
                          subgroup_ids=[int(eligible[a]), int(eligible[b])],
                          mst_rank=rank, distance=distance, examples=packet))
    return plans


def attach_text(packet, documents):
    """Add source text locally, masking obvious email addresses and URLs."""
    output = []
    for example in packet:
        text = documents[example["id"]]["text"]
        text = re.sub(r"https?://[^\s<>]+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
                      "[redacted]", text, flags=re.IGNORECASE)
        output.append({**example, "text": text})
    return output
