"""Exact Euclidean MST cuts with a minimum size per connected group."""
import numpy as np
from scipy.spatial.distance import cdist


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


def cut_tree(parent, weight, count, minimum):
    """Take the longest available cuts that still allow the full partition.

    A rooted tree's maximum number of groups is found by peeling a subtree
    as soon as its remaining size reaches minimum. Such a minimal subtree
    can intersect at most one valid group (the one through its root).
    Any small remainder at the component root can join a neighboring group.
    A second pass computes that capacity from each side of every edge.
    """
    n = len(parent)
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[int(parent[v])].append(v)
    order = [0]
    for u in order:
        order.extend(children[u])
    edges = sorted(range(1, n), key=lambda v: (-weight[v], v))
    cut = [False] * n
    for _ in range(1, count):
        down_count, down_rest = [0] * n, [0] * n
        inside_count, inside_size = [0] * n, [1] * n
        for u in reversed(order):
            c, r = inside_count[u], inside_size[u]
            down_count[u], down_rest[u] = (c+1, 0) if r >= minimum else (c, r)
            if u and not cut[u]:
                p = parent[u]
                inside_count[p] += down_count[u]
                inside_size[p] += down_rest[u]
        capacity = down_count[0] + sum(down_count[v] for v in range(1, n) if cut[v])
        if capacity < count:
            raise InfeasibleTreeCut(
                f"The tree can make at most {capacity} clusters with at least {minimum} documents each. "
                f"Lower Number of clusters (currently {count}) or Minimum cluster size."
            )

        up_count, up_rest = [0] * n, [0] * n
        component_capacity = [0] * n
        component_capacity[0] = down_count[0]
        for u in order:
            if u and cut[u]:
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
