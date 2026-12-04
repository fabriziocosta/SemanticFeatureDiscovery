# Interactive Semantic Feature Discovery

**Status:** First requirements draft. This is a specification, not a deployed service.

## 1. Goal

A web app for exploring a corpus and running SemanticFeatureDiscovery without opening notebooks. Start with a ZIP upload, show a useful baseline before any model calls, and let the user run and inspect semantic discovery one round at a time. Use 20 Newsgroups as the worked example and initial acceptance dataset.

## 2. Upload and preview

- Accept a ZIP of UTF-8 `.txt` or `.md` files, nested or flat. Use the normalized relative path as a stable document ID; preserve the original display name and text. Do not silently collapse documents with distinct IDs.
- Optional root `metadata.csv` with `path,label` and optional `title`. Match by relative path, preview the result, report unmatched or duplicated paths, and allow unlabeled rows. Also offer to use category folders as labels after preview and explicit selection; do not assume that nesting means class membership.
- Add a **Load 20 Newsgroups example** action and provide equivalent labeled and unlabeled ZIP examples. Start the demo small; users can import the full data.
- Preview document count, lengths, label counts, and warnings before analysis. Reject unsafe archive entries, enforce compressed and expanded size limits, and report skipped unsupported, invalid, or empty files. Uploaded text is untrusted data, never code or instructions.

## 3. Filters before modelling

**Length.** Show a histogram of word counts and editable minimum and maximum, with both bounds optional. Report how many documents would be excluded by each rule, show sample rows, and allow undo/reset. When labels exist, show how exclusions affect each class.

**Unusual documents.** Default to **off**. Offer a preview based on high-dimensional text geometry: fit a small truncated SVD on sparse TF-IDF (the practical PCA-like option here), then rank documents by distance from a robust centre in that space. Start with an adjustable percentile rule that flags, for example, the most unusual 5%; do not discard anything until the user applies it. Don't use one standard deviation in every component or distance on the two-dimensional display. Either can discard useful rare topics. Make flagged examples inspectable and reversible. A global rule can also flag coherent small classes; show per-class counts when available.

Applying filters creates a new analysis snapshot without deleting source files. Fit the final TF-IDF and IMSTE baseline on the included documents. If labels are used for predictive evaluation, learn vocabulary and any distribution-dependent filter thresholds on training data only; report held-out coverage separately.

## 4. Baseline map and controls

1. Show a two-dimensional **Plotly** scatterplot of the TF-IDF baseline embedded with **IMSTE**. Keep one stable document ID per point. Support pan, zoom, selection, and hover previews; clicking a point opens the source text in a side panel.
2. Offer coloring by cluster or supplied label. Keep HDBSCAN noise visible as a separate category, but out of unsupervised question-generation packets. Use labels for supervised discovery only when that mode is selected.
3. Keep the primary controls small: **number of minimum spanning trees**, **gravity strength**, **number of discovery rounds**, and **supervised / unsupervised** where labels are available. Suggested starting values: three trees, zero gravity, three rounds. Keep model presets, worker count, embedding dimensions other than the display, and clustering details under Advanced. Tune layout without repeating model requests when the feature matrix has not changed.

## 5. Semantic rounds

- Reuse the existing Python package, IMSTE, HDBSCAN, scoring cache, and `ModelSuite`; do not fork the notebook logic into the UI.
- **Supervised:** labels guide which classes to contrast and how candidate or merged questions are evaluated. The scoring model still receives only one document and its questions. Enable supervised discovery only when there are enough labeled rows per class. Unlabeled rows may be displayed and later scored with the frozen bank without contributing to supervised fitting.
- **Unsupervised:** ask questions that distinguish nearby clusters or reveal concrete differences within a cluster. Screen out redundant questions using reserved documents and frozen cluster/subgroup contrasts.
- Show baseline and completed rounds, with an option to compare two maps and find the same document in either. Show which questions were retained, added, merged, or dropped, and the applicability and affirmative-support product for each selected document. Preserve previous rounds and reuse cached scores.
- Make model calls explicit with **Run next round** and **Run remaining rounds**. Show phase, progress, and elapsed time. Allow cancellation between work units; keep the last completed result usable. Export a run configuration, questions, coordinates, and features.

## 6. Server and implementation order

Start with a local Python server, a browser UI, and a background job for long runs. Default to local Ollama; no document text leaves the machine in that mode. If a hosted model preset is selected, explain what text will leave the machine before model calls. Use per-run storage, keep credentials server-side, and offer explicit deletion of uploads and generated caches. Hosted or multi-user deployment is a separate decision.

1. **Import and map:** ZIP validation, preview, length filtering, TF-IDF, IMSTE and a browsable Plotly map.
2. **Refine:** preview unusual-document filtering, add model presets and run a single supervised or unsupervised round in the background.
3. **Compare and export:** iterate with caching, preserve round history, show question and model diagnostics, and export reproducible results.

## 7. Acceptance checks

- A flat unlabeled ZIP and a nested ZIP with partially labeled metadata both import, preview correctly, and produce a baseline map without any model call.
- On the 20 Newsgroups demo, length and outlier filters show affected rows and class counts where available, and resetting restores the original included set.
- Point selection opens the matching document before and after a round. Changing display-only controls does not rescore documents.
- The same labeled slice works in both discovery modes; disabling labels for discovery does not remove them as a display option.
- Cancelling a round leaves the baseline and prior completed rounds available, and restarting reuses valid cached scores.
