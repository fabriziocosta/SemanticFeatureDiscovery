# Hierarchical density tree

In **Settings → Clustering**, new Studio runs default to
**Density tree (hierarchical, local density)**. It measures density using
the inverse distances to up to 64 nearest other documents, then uses the
hierarchical parent search and cut described below. **Density tree
(hierarchical)** instead includes distant contributions to density.
Both use the analysis embedding, not the separate 2D display.

Plain **Density tree** uses exact global density through 2,048 documents,
then switches to local 64-neighbor density; its cut is not hierarchical.
Saved maps and method choices are unchanged. Recomputing an old plain
Density tree run above 2,048 can produce different labels because it now
uses local density. See [all clustering methods](../apps/interactive-discovery/README.md#clustering-methods).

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

Run `python experiments/benchmark_density_tree.py` for separated basins,
add `--profile unequal` for overlapping, unequal-density basins, or pass
`--coordinates analysis.npy` to reuse saved analysis coordinates. The
benchmark distinguishes the exact global reference, the standard production
method, and both hierarchical methods. `--exact-limit` skips the quadratic
reference above the given row count; it does not change any production method.

It reports tree build time, total time, cluster sizes, adjusted Rand index,
the weakest best-matched cluster overlap (Jaccard), and shared longest links.
Longest links are diagnostic candidates, not necessarily the selected cuts.
Compare the two hierarchical modes directly to isolate the change in density,
since they use the same parent search and cut.

### Initial measurements for global hierarchical density

The table predates the local-hierarchical method. Its exact arm used the original
all-pairs kernel, as in [the pre-merge source](https://github.com/fabriziocosta/SemanticFeatureDiscovery/tree/21b519d63c07004b6a8a0a9c5ac1f1b85f708933).
The table does not describe the new default.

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
