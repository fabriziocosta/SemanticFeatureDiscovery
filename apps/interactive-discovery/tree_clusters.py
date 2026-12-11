"""Euclidean MST and density-parent trees with minimum-size cuts."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree


class InfeasibleTreeCut(ValueError):
    """The requested count and minimum size cannot both be met."""


def euclidean_tree(x):
    """Prim's algorithm on the complete Euclidean graph, using linear memory."""
    x = np.asarray(x, dtype=float, order="C")
    n = len(x)
    parent = np.full(n, -1, dtype=int)
    weight = np.zeros(n, dtype=float)
    used = np.zeros(n, dtype=bool)
    nearest = np.full(n, np.inf)
    source = np.zeros(n, dtype=int)
    distances = np.empty((1, n), dtype=float)
    u = 0
    for _ in range(n - 1):
        used[u] = True
        nearest[u] = np.inf
        cdist(x[u:u+1], x, "sqeuclidean", out=distances)
        improve = (distances[0] < nearest) & ~used
        source[improve] = u
        nearest[improve] = distances[0, improve]
        u = int(np.argmin(nearest))
        parent[u], weight[u] = source[u], nearest[u]
    return parent, weight


def _exact_density_tree(x, *, progress=None):
    """Connect each point to its nearest predecessor in descending density order.

    Density is the sum of inverse Euclidean distances to all other points.
    Equal densities are ordered by document index. Coincident and nearly
    coincident distances are floored at 1e-12 times the coordinate span.
    Two blocked passes compute exact distances without an n-by-n allocation.
    """
    x = np.asarray(x, dtype=float, order="C")
    n = len(x)
    if not n:
        raise ValueError("A density tree needs at least one point.")
    span = float(np.ptp(x, axis=0).max())
    floor = max(span * 1e-12, np.finfo(float).tiny) if span else np.finfo(float).eps
    block = max(1, min(n, 128, (1 << 20) // n))
    density = np.empty(n, dtype=float)
    for start in range(0, n, block):
        if progress:
            progress(f"Measuring density for {n:,} documents", start, n)
        stop = min(start + block, n)
        distance = cdist(x[start:stop], x)
        np.maximum(distance, floor, out=distance)
        distance[np.arange(stop - start), np.arange(start, stop)] = np.inf
        np.reciprocal(distance, out=distance)
        density[start:stop] = distance.sum(axis=1)
    order = np.lexsort((np.arange(n), -density))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    parent = np.full(n, -1, dtype=int)
    weight = np.zeros(n, dtype=float)
    for start in range(0, n, block):
        if progress:
            progress(f"Linking {n:,} documents by density", start, n)
        stop = min(start + block, n)
        rows = np.arange(start, stop)
        distance = cdist(x[start:stop], x)
        distance[rank[None, :] >= rank[rows, None]] = np.inf
        nearest = distance.argmin(axis=1)
        keep = rank[rows] != 0
        parent[rows[keep]] = nearest[keep]
        weight[rows[keep]] = distance[np.arange(len(rows))[keep], nearest[keep]]
    return parent, weight


def density_tree(x, *, progress=None, neighbors=64, exact_threshold=2048):
    """Build a density-parent tree, using local density for large inputs.

    Small inputs retain the original global inverse-distance density.
    Larger inputs use the sum of inverse distances to k nearest neighbors.
    A divide-and-conquer search over density ranks finds the exact nearest
    higher-ranked point under that local density, even at local maxima.
    KD-tree performance depends on dimensionality and data distribution.
    """
    x = np.asarray(x, dtype=float, order="C")
    n = len(x)
    if not n:
        raise ValueError("A density tree needs at least one point.")
    if neighbors < 1:
        raise ValueError("neighbors must be positive.")
    if n <= exact_threshold or n == 1:
        return _exact_density_tree(x, progress=progress)
    k = min(neighbors, n - 1)
    span = float(np.ptp(x, axis=0).max())
    floor = max(span * 1e-12, np.finfo(float).tiny) if span else np.finfo(float).eps
    index = cKDTree(x)
    density = np.empty(n, dtype=float)
    block = max(1, min(8192, (1 << 20) // (k + 1)))
    for start in range(0, n, block):
        if progress:
            progress(f"Measuring local density for {n:,} documents", start, n)
        stop = min(n, start + block)
        distances, indices = index.query(x[start:stop], k=k + 1)
        # Remove self explicitly; ties can place self anywhere or omit it.
        distances[indices == np.arange(start, stop)[:, None]] = np.inf
        distances = np.partition(distances, k - 1, axis=1)[:, :k]
        density[start:stop] = (1.0 / np.maximum(distances, floor)).sum(axis=1)
    del index
    order = np.lexsort((np.arange(n), -density))
    parent = np.full(n, -1, dtype=int)
    weight = np.full(n, np.inf)
    weight[order[0]] = 0.0
    if progress:
        progress(f"Linking {n:,} documents by local density", 0, n)
    # Each pair of ranks belongs to exactly one left/right split.
    # Query only earlier ranks; every non-root gets a valid parent.
    def link(lo, hi):
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        left = order[lo:mid]
        tree = cKDTree(x[left])
        for start in range(mid, hi, 8192):
            rows = order[start:min(start + 8192, hi)]
            d, j = tree.query(x[rows], k=1)
            p = left[j]
            improve = (d < weight[rows]) | (
                (d == weight[rows]) & (p < parent[rows]))
            parent[rows[improve]] = p[improve]
            weight[rows[improve]] = d[improve]
        del tree
        link(lo, mid)
        link(mid, hi)
    link(0, n)
    if progress:
        progress(f"Linking {n:,} documents by local density", n, n)
    return parent, weight


def cut_tree(parent, weight, count, minimum, *, progress=None, sizes=None):
    """Take the longest available cuts that still allow the full partition.

    A rooted tree's maximum number of groups is found by peeling a subtree
    as soon as its remaining size reaches minimum. Such a minimal subtree
    can intersect at most one valid group (the one through its root).
    Any small remainder at the component root can join a neighboring group.
    A second pass computes that capacity from each side of every edge.
    """
    n = len(parent)
    root = next(i for i, p in enumerate(parent) if p < 0)
    vertices = [v for v in range(n) if v != root]
    children = [[] for _ in range(n)]
    for v in vertices:
        children[int(parent[v])].append(v)
    order = [root]
    for u in order:
        order.extend(children[u])
    edges = sorted(vertices, key=lambda v: (-weight[v], v))
    cut = [False] * n
    message=f"Cutting the tree into {count:,} clusters from {n:,} documents"
    if progress:
        progress(message,0,count-1)
    if minimum == 1:
        for v in edges[:count-1]:
            cut[v] = True
    group_sizes = [1] * n if sizes is None else list(map(int, sizes))
    for step in range(1, count if minimum > 1 else 1):
        if progress:
            progress(message, step-1, count-1)
        down_count, down_rest = [0] * n, [0] * n
        inside_count, inside_size = [0] * n, group_sizes.copy()
        for u in reversed(order):
            c, r = inside_count[u], inside_size[u]
            down_count[u], down_rest[u] = (c+1, 0) if r >= minimum else (c, r)
            if u != root and not cut[u]:
                p = parent[u]
                inside_count[p] += down_count[u]
                inside_size[p] += down_rest[u]
        capacity = down_count[root] + sum(down_count[v] for v in vertices if cut[v])
        if capacity < count:
            raise InfeasibleTreeCut(
                f"The tree can make at most {capacity} clusters with at least {minimum} documents each. "
                f"Lower Number of clusters (currently {count}) or Minimum cluster size."
            )

        up_count, up_rest = [0] * n, [0] * n
        component_capacity = [0] * n
        component_capacity[root] = down_count[root]
        for u in order:
            if u != root and cut[u]:
                component_capacity[u] = down_count[u]
            c = inside_count[u] + up_count[u]
            r = inside_size[u] + up_rest[u]
            for v in children[u]:
                if not cut[v]:
                    vc, vr = c-down_count[v], r-down_rest[v]
                    up_count[v], up_rest[v] = (vc+1, 0) if vr >= minimum else (vc, vr)
                    component_capacity[v] = component_capacity[u]

        # Keep enough capacity in the rest of the forest for later cuts.
        v = next(v for v in edges if not cut[v] and down_count[v] and up_count[v]
                 and capacity-component_capacity[v]+down_count[v]+up_count[v] >= count)
        cut[v] = True

    labels = np.zeros(n, dtype=int)
    group = 0
    for v in order[1:]:
        if cut[v]:
            group += 1
            labels[v] = group
        else:
            labels[v] = labels[parent[v]]
    _, first = np.unique(labels, return_index=True)
    return np.argsort(np.argsort(first))[labels]


def cut_tree_coarse(parent, weight, count, minimum, *, progress=None, initial_budget=None):
    """Contract short edges first; reopen more edges if the coarse cut fails.

    The first feasible coarse cut preserves count and size, but need not pick
    the identical edges as the unrestricted, longest-feasible cut.
    """
    n = len(parent)
    budget = max(count - 1, initial_budget if initial_budget is not None else max(1024, 16 * count))
    if budget >= n - 1:
        return cut_tree(parent, weight, count, minimum, progress=progress)
    children = np.flatnonzero(parent >= 0)
    while budget < len(children):
        if progress:
            progress(f"Checking {budget:,} candidate cuts for {count:,} clusters from {n:,} documents", 0, count - 1)
        values = weight[children]
        threshold = np.partition(values, len(children) - budget)[len(children) - budget]
        longer = children[values > threshold]
        ties = children[values == threshold][:budget - len(longer)]
        candidates = np.concatenate((longer, ties))
        contract = parent >= 0
        contract[candidates] = False
        rows = np.flatnonzero(contract)
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, parent[rows])), shape=(n, n))
        groups, membership = connected_components(graph, directed=True, connection="weak")
        branch = membership[candidates]
        coarse_parent = np.full(groups, -1, dtype=np.int64)
        coarse_weight = np.zeros(groups)
        coarse_parent[branch] = membership[parent[candidates]]
        coarse_weight[branch] = weight[candidates]
        sizes = np.bincount(membership, minlength=groups)
        try:
            coarse_labels = cut_tree(coarse_parent, coarse_weight, count, minimum, sizes=sizes)
        except InfeasibleTreeCut:
            budget *= 2
            continue
        labels = coarse_labels[membership]
        _, first = np.unique(labels, return_index=True)
        labels = np.argsort(np.argsort(first))[labels]
        if len(first) != count or np.bincount(labels).min() < minimum:
            raise RuntimeError("Coarse tree cut violated the requested cluster constraints.")
        return labels
    return cut_tree(parent, weight, count, minimum, progress=progress)
