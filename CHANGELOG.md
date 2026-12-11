# Changelog

## v0.1.14

- Update the standalone density guide and benchmark to distinguish the exact
  reference, standard production method, and both hierarchical modes.

## v0.1.13

- Default new runs to hierarchical density trees with local 64-neighbor density.
  Preserve saved clustering choices and keep the original global and standard methods.

## v0.1.12

- Default to Hybrid shortlist scoring, or Lexical shortlist with a TF-IDF-only baseline.
  Exhaustive remains available.

## v0.1.11

- Speed up the standard Density tree on larger inputs using local k-nearest-neighbor
  density. The default hierarchical method is unchanged.

## v0.1.10

- Add opt-in lexical and hybrid shortlists for document scoring and a TF-IDF-only text baseline.
- Keep checked pairs separate from zero-filled features and provide an exhaustive-round recall benchmark.

## v0.1.9

- Select multiple legend entries with Shift-click without changing the map scale.
- Add editable numeric values and step arrows to all three map appearance sliders.

## v0.1.8

- Add live point transparency to both Semantic Studio maps without resetting zoom.

## v0.1.7

- Remove the optimisation epoch cap for both IMSTE display and analysis embeddings.

## v0.1.6

- Show elapsed time on each completed progress step, or explain when the run did not record it.

## v0.1.5

- Adjust how strongly word count affects map dot sizes, independently of overall dot size.

## v0.1.4

- Explain progress with phase cards, step states, measured durations, and clearer ETA scope.

## v0.1.3

- Use “Inducing titles” in cluster-title progress.
- Keep Color by in the main toolbar and collapse Marker outline, Dot size, and Palette under Map appearance.
- Default new runs to hierarchical density clustering while preserving saved runs' methods.

## v0.1.2

- Automatically open new runs with a local TF-IDF and 2D IMSTE dataset preview. Labeled datasets show class counts and a map colored by label. Discovery still starts with Next.
- Keep the question buttons in the Questions panel, not the map toolbar.

## v0.1.1

- Added UMAP as a 2D display option alongside IMSTE.
- Unified automatic discovery around clusters; kept class questions available for labeled data.
- Made questions and clusters inspectable during runs and enabled 2D redraws from saved round data without blocking discovery.
- Show the running server version in the Studio header. The single source of truth is `src/semantic_feature_discovery/_version.py`; tag releases as `vMAJOR.MINOR.PATCH`.
