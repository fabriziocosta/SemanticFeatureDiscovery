"""Compare density trees on synthetic basins or saved analysis coordinates."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps/interactive-discovery"))
from hierarchical_density import hierarchical_density_tree
from tree_clusters import cut_tree, cut_tree_coarse, density_tree


def run(x, count, minimum, exact_limit):
    results = {}
    for name, build, cut in (
        ("exact", density_tree, cut_tree),
        ("hierarchical", hierarchical_density_tree, cut_tree_coarse),
    ):
        if name == "exact" and len(x) > exact_limit:
            continue
        start = time.perf_counter()
        parent, weights = build(x)
        built = time.perf_counter()
        labels = cut(parent, weights, count, minimum)
        elapsed = time.perf_counter() - start
        children = np.flatnonzero(parent >= 0)
        longest = np.lexsort((children, -weights[children]))[:count - 1]
        largest = set(zip(children[longest], parent[children[longest]]))
        results[name] = labels, largest, elapsed
        print(f"{len(x):>9,} {name:12} tree {built-start:.3f}s  total {elapsed:.3f}s  "
              f"sizes {sorted(map(int, np.bincount(labels)))}", flush=True)
    if "exact" in results:
        ref, ref_edges, ref_time = results["exact"]
        trial, trial_edges, trial_time = results["hierarchical"]
        print(f"  {ref_time/trial_time:.2f}x  ARI {adjusted_rand_score(ref, trial):.4f}  "
              f"identical longest links {len(ref_edges & trial_edges)}/{len(ref_edges)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 8000, 20000, 100000])
    parser.add_argument("--coordinates", type=Path, help="Optional .npy matrix of saved analysis coordinates")
    parser.add_argument("--exact-limit", type=int, default=20_000)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--minimum", type=int, default=100)
    args = parser.parse_args()
    if args.coordinates:
        run(np.load(args.coordinates, allow_pickle=False), args.clusters, args.minimum, args.exact_limit)
        return
    rng = np.random.default_rng(13)
    for size in args.sizes:
        means = rng.normal(size=(args.clusters, 3)) * 18
        x = means[np.arange(size) * args.clusters // size] + rng.normal(size=(size, 3))
        run(x, args.clusters, args.minimum, args.exact_limit)


if __name__ == "__main__":
    main()
