# Changelog

## v0.1.2

- Automatically open new runs with a local TF-IDF and 2D IMSTE dataset preview. Labeled datasets show class counts and a map colored by label. Discovery still starts with Next.
- Keep the question buttons in the Questions panel, not the map toolbar.

## v0.1.1

- Added UMAP as a 2D display option alongside IMSTE.
- Unified automatic discovery around clusters; kept class questions available for labeled data.
- Made questions and clusters inspectable during runs and enabled 2D redraws from saved round data without blocking discovery.
- Show the running server version in the Studio header. The single source of truth is `src/semantic_feature_discovery/_version.py`; tag releases as `vMAJOR.MINOR.PATCH`.
