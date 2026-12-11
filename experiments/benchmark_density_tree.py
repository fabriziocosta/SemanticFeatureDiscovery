"""Compare density trees on synthetic basins or saved analysis coordinates."""
import argparse
from functools import partial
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
        ("exact global", partial(density_tree, exact_threshold=len(x)), cut_tree),
        ("standard production", density_tree, cut_tree),
        ("hierarchical global", hierarchical_density_tree, cut_tree_coarse),
        ("hierarchical local", partial(hierarchical_density_tree, density_neighbors=64), cut_tree_coarse),
    ):
        if name == "exact global" and len(x) > exact_limit:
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
        print(f"{len(x):>9,} {name:22} tree {built-start:.3f}s  total {elapsed:.3f}s  "
              f"sizes {sorted(map(int, np.bincount(labels)))}", flush=True)
    reference = "exact global"
    if reference in results:
        for name in results:
            if name != reference:
                compare(reference, name, results)
    compare("hierarchical global", "hierarchical local", results)


def compare(reference, trial, results):
    ref, ref_edges, ref_time = results[reference]
    labels, edges, elapsed = results[trial]
    overlaps = np.zeros((int(ref.max())+1,int(labels.max())+1),dtype=int)
    np.add.at(overlaps,(ref,labels),1)
    unions = overlaps.sum(axis=1)[:,None] + overlaps.sum(axis=0)[None,:] - overlaps
    worst = np.min((overlaps/unions).max(axis=1))
    print(f"  {trial} vs {reference}: {ref_time/elapsed:.2f}x  "
          f"ARI {adjusted_rand_score(ref, labels):.4f}  weakest best overlap {worst:.4f}  "
          f"identical longest links {len(ref_edges & edges)}/{len(ref_edges)}", flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 8000, 20000, 100000])
    parser.add_argument("--coordinates", type=Path, help="Optional .npy matrix of saved analysis coordinates")
    parser.add_argument("--exact-limit", type=int, default=20_000,
                        help="Skip the quadratic global reference above this size (0 skips it)")
    parser.add_argument("--profile", choices=["separated","unequal"], default="separated",
                        help="Synthetic geometry; ignored when --coordinates is supplied")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--minimum", type=int, default=100)
    args = parser.parse_args()
    if args.coordinates:
        run(np.load(args.coordinates, allow_pickle=False), args.clusters, args.minimum, args.exact_limit)
        return
    rng = np.random.default_rng(13)
    for size in args.sizes:
        means = rng.normal(size=(args.clusters, 3)) * (18 if args.profile=="separated" else 1.5)
        groups = np.arange(size) * args.clusters // size
        widths = np.ones(args.clusters) if args.profile=="separated" else np.geomspace(.12,1.2,args.clusters)
        x = means[groups] + widths[groups,None] * rng.normal(size=(size, 3))
        run(x, args.clusters, args.minimum, args.exact_limit)


if __name__ == "__main__":
    main()
