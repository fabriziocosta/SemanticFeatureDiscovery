"""Hierarchical inverse-distance density and density-ranked parent search."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _add_density(index, node, queries, rows, density, floor, opening):
    """Add this subtree's contribution to selected queries."""
    if rows.size == 0:
        return
    members = index.indices[node.start_idx:node.end_idx]
    # Use the enclosing box's bounding sphere; it also contains every member.
    cloud = index.data[members]
    low, high = cloud.min(axis=0), cloud.max(axis=0)
    center = low + (high - low) / 2
    radius = np.linalg.norm((high - low) / 2)
    distance = np.linalg.norm(queries[rows] - center, axis=1)
    far = (radius <= opening * distance) & (distance - radius > floor)
    density[rows[far]] += len(members) / distance[far]
    near = rows[~far]
    if node.lesser is not None:
        _add_density(index, node.lesser, queries, near, density, floor, opening)
        _add_density(index, node.greater, queries, near, density, floor, opening)
    elif near.size:
        # A leaf may exceed leafsize (e.g. many identical coordinates).
        # Collapse identical points to a multiplicity to keep that case linear.
        if radius == 0:
            d = np.maximum(distance[~far], floor)
            inside = distance[~far] == 0
            density[near] += (len(members) - inside.astype(np.int64)) / d
        else:
            for start in range(0, near.size, 4096):
                batch = near[start:start + 4096]
                d = cdist(queries[batch], cloud)
                np.maximum(d, floor, out=d)
                d[batch[:, None] == members[None, :]] = np.inf
                density[batch] += np.reciprocal(d).sum(axis=1)


def _density(index, floor, opening):
    x = index.data
    result = np.zeros(len(x))
    _add_density(index, index.tree, x, np.arange(len(x)), result, floor, opening)
    return result


def local_knn_density(index, floor, neighbors=64, progress=None):
    """Sum inverse distances to the nearest other points in bounded batches."""
    x = index.data
    n = len(x)
    density = np.zeros(n, dtype=float)
    k = min(neighbors, n - 1)
    if not k:
        return density
    block = max(1, min(8192, (1 << 20) // (k + 1)))
    for start in range(0, n, block):
        if progress:
            progress(f"Measuring local density for {n:,} documents", start, n)
        stop = min(n, start + block)
        distances, indices = index.query(x[start:stop], k=k + 1)
        # Remove self explicitly: ties can move self or omit it entirely.
        distances[indices == np.arange(start, stop)[:, None]] = np.inf
        nearest = np.partition(distances, k - 1, axis=1)[:, :k]
        density[start:stop] = np.reciprocal(np.maximum(nearest, floor)).sum(axis=1)
    return density


def _local_parents(index, rank, neighbors, parent, weight):
    """Resolve points with an eligible parent in their exact local neighborhood."""
    x = index.data
    k = min(neighbors + 2, len(x))
    for start in range(0, len(x), 4096):
        stop = min(start + 4096, len(x))
        rows = np.arange(start, stop)
        d, candidates = index.query(x[rows], k=k)
        eligible = rank[candidates] < rank[rows, None]
        found = eligible.any(axis=1)
        pos = eligible.argmax(axis=1)
        # Widen on a tie at the k boundary to permit a stable global choice.
        found &= (pos < k - 1) & (d[np.arange(len(rows)), pos] < d[:, -1])
        keep = rows[found]
        if keep.size:
            minimum = d[found, pos[found]]
            best = (d[found] == minimum[:, None]) & eligible[found]
            parent[keep] = np.where(best, candidates[found], len(x)).min(axis=1)
            weight[keep] = minimum


def _prefix_parents(x, order, unresolved, parent, weight, eps):
    """Search each point's full higher-density prefix via disjoint rank blocks.

    At a binary split, every higher-ranked point in the left block is eligible
    for every query in the right block. Recursing omits no prefix block.
    """
    def visit(start, stop, queries):
        if stop - start < 2 or not queries.size:
            return
        mid = (start + stop) // 2
        split = np.searchsorted(queries, mid)
        ranks = queries[split:]
        if ranks.size:
            rows = order[ranks]
            donors = order[start:mid]
            tree = cKDTree(x[donors])
            for offset in range(0, len(rows), 16384):
                r = rows[offset:offset + 16384]
                d, idx = tree.query(x[r], eps=eps)
                p = donors[idx]
                better = (d < weight[r]) | ((d == weight[r]) & (p < parent[r]))
                parent[r[better]] = p[better]
                weight[r[better]] = d[better]
        visit(start, mid, queries[:split])
        visit(mid, stop, ranks)

    visit(0, len(order), unresolved)


def hierarchical_density_tree(x, *, opening=.25, neighbors=32, parent_eps=.05,
                              density_neighbors=None, progress=None):
    """Return a single parent tree in the analysis embedding, without all pairs.

    Density uses exact nearby contributions and grouped distant contributions
    unless density_neighbors is set, in which case only those neighbors count.
    Parent distances are measured between points; epsilon only controls search.
    Density ties are ranked by row index, guaranteeing exactly one root.
    """
    x = np.asarray(x, dtype=float, order="C")
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("A density tree needs finite coordinates.")
    if (not 0 <= opening < 1 or neighbors < 1 or parent_eps < 0
            or (density_neighbors is not None and (type(density_neighbors) is not int or density_neighbors<1))):
        raise ValueError("Invalid hierarchical density-tree search settings.")
    n = len(x)
    parent = np.full(n, -1, dtype=np.int64)
    weight = np.zeros(n)
    if n == 1:
        return parent, weight
    if progress:
        progress(f"Estimating density for {n:,} documents", 0, n)
    span = float(np.ptp(x, axis=0).max())
    floor = max(span * 1e-12, np.finfo(float).tiny) if span else np.finfo(float).eps
    index = cKDTree(x, leafsize=32)
    density = (_density(index, floor, opening) if density_neighbors is None else
               local_knn_density(index, floor, density_neighbors, progress))
    order = np.lexsort((np.arange(n), -density))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    if progress:
        progress(f"Linking {n:,} documents by density", 0, n)
    weight.fill(np.inf)
    _local_parents(index, rank, neighbors, parent, weight)
    unresolved = np.flatnonzero(parent[order] < 0)
    _prefix_parents(x, order, unresolved[unresolved != 0], parent, weight, parent_eps)
    weight[order[0]] = 0
    if progress:
        progress(f"Linked {n:,} documents by density", n, n)
    return parent, weight
