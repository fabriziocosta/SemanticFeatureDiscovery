# Hierarchical density tree

In Studio, choose **Settings → Clustering → Density tree (hierarchical)**.
It clusters the same analysis embedding as the exact Density tree, not the
separate 2D display or the feature-space graph IMSTE may use during embedding.
Both methods accept a requested cluster count and minimum cluster size. New
runs use the hierarchical method by default. Choose **Density tree** for an
exact comparison. Saved runs retain their selected method.

## Estimate global density without all pairs

Density is the sum of inverse Euclidean distances to every other document.
Approximate this sum with a spatial KD tree over the analysis coordinates:
a distant region contributes its point count divided by the distance to the
center of its enclosing box. If the box's enclosing radius is more than a
quarter of that distance, or the region can touch the distance floor, descend
and refine instead. At a nearby leaf, evaluate individual distances exactly
and exclude the query row. Coincident points still contribute with the same
floored distance as in the exact implementation. This keeps far-field mass:
summing only k nearest inverse distances would change the density definition.
The opening test bounds the relative error of each grouped contribution by
the opening ratio under ordinary finite Euclidean geometry. It does not
guarantee that close density ranks are preserved.

## Connect peaks across basins

Prefer a higher-density point, breaking density ties by input order so there
is one root and no cycles. Resolve points whose closest eligible parent is
already in their exact local neighborhood (32 neighbors by default). For
the others, search the entire higher-ranked prefix using a binary hierarchy
over density rank. A split tests right-block queries against the left-block
spatial index; recurse until the search has covered every eligible block.
The spatial queries allow a 5% nearest-distance tolerance in these blocks,
relative to the estimated density ranks. Final edges join actual points and
use their Euclidean distances. A basin peak is not forced to link locally or
to jump directly to the highest-density point. Do not use the IMSTE input
graph as a substitute, as its geometry can differ from the analysis embedding.

## Cut the tree without undersized clusters

Start with the longest candidate edges and contract the others. Coarse nodes
carry counts of their original documents. Apply the existing feasibility-aware
tree cut on those counts, then expand the labels and check the count and size
on original rows. If a coarse partition is infeasible, double the candidate
pool and retry, falling back to the full tree when necessary. The first
feasible coarse solution can differ from the unrestricted longest-feasible
cut. Neither method promises a partition if no set of cuts in its tree meets
both constraints.

## Verify accuracy and speed

Run `python experiments/benchmark_density_tree.py` for repeatable separated
3D basins or pass `--coordinates analysis.npy` with the analysis coordinates
of a saved run. The benchmark reports end-to-end time, cluster sizes, adjusted
Rand index against the exact method, and matching endpoints among the longest
links. Longest links are diagnostic candidates, not necessarily the selected
cuts when a minimum size is imposed. Check exact-vs-hierarchical comparisons
on overlapping groups and real embeddings, not just separated test basins.
Use `--exact-limit` to cap quadratic reference runs.

### Initial measurements

Single cloud CPU, five requested clusters. Synthetic minimum size 100; Aesop
minimum size 10. Aesop used the 313 bundled fables, TF-IDF reduced to 50
components, then the Studio analysis IMSTE layout (3D, seed 13).

| Dataset | Exact total | Hierarchical total | Cluster ARI | Identical longest links |
|---|---:|---:|---:|---:|
| Aesop, 313 | 0.004 s | 0.011 s | 1.00 | 4/4 |
| Synthetic, 2,000 | 0.075 s | 0.061 s | 1.00 | 4/4 |
| Synthetic, 8,000 | 0.829 s | 0.264 s | 1.00 | 4/4 |
| Synthetic, 20,000 | 5.173 s | 1.351 s | 1.00 | 1/4 |
| Synthetic, 100,000 | Not run | 15.546 s | Not measured | Not measured |

The 100,000-point run returned five clusters of 20,000 points. These are
initial timing and agreement checks, not a claim of fixed speedup on real
corpora. In particular, the exact method remains cheaper for small Aesop.

## From a single machine to a billion rows

The implementation here is in-memory and single-machine. It does not
materialize an all-pairs matrix, but dense or high-dimensional geometry can
still produce expensive searches. It does not yet provide an end-to-end
billion-row pipeline. The storage and execution plan is:

1. Use stable global document IDs and store analysis coordinates in
   memory-mapped or partitioned arrays. Spatially partition the embedding;
   keep region bounding boxes, point counts and centers in a shared upper
   tree. Batch local reads and refine only regions whose density contribution
   cannot be approximated at the required tolerance.
2. Checkpoint densities, then globally sort by density and ID using an external
   merge. Build spatial indexes for blocks of ranks. Route unresolved parent
   queries only to blocks intersecting their higher-density prefix. Use
   distance bounds to avoid loading blocks that cannot improve the current
   candidate; keep a cross-shard search path for basin peaks.
3. Write the parent and distance arrays in shards. Retain the longest candidate
   edges globally, stream contraction counts, and perform the weighted cut on
   that much smaller tree. If the cut is infeasible, reopen more original
   edges and recompute the affected counts. Expand labels by streaming again.
4. Measure memory, bytes read across shards, parent-search tail latency and
   preserved bridge edges as the corpus grows. Check cluster cut feasibility
   after every run. Partitioned ingestion, distributed indexing and
   visualization sampling are separate requirements; a faster density tree
   alone does not make Studio a billion-document app.

Even compact storage at one billion rows is substantial: float32 3D
coordinates, 64-bit parent IDs and float32 edge lengths alone take about
24 GB before densities, ordering, labels, index data or workspace files.
