# Interactive Semantic Feature Discovery

**Status:** Implemented as a local app. See the [run instructions](README.md). No hosted deployment.

## 1. Goal

A web app for exploring a corpus and running SemanticFeatureDiscovery without opening notebooks. Start with a local dataset path, show a useful baseline before any model calls, and let the user run and inspect semantic discovery one round at a time. Use 20 Newsgroups as the worked example and initial acceptance dataset.

## 2. Upload and preview

- Accept a local folder or ZIP of UTF-8 `.txt` or `.md` files, nested or flat. Use the normalized relative path as a stable document ID; preserve the original display name and text. Do not silently collapse documents with distinct IDs.
- Optional root `metadata.csv` with `path,label` and optional `title`. Match by relative path, preview the result, report unmatched or duplicated paths, and allow unlabeled rows. Also offer to use category folders as labels after preview and explicit selection; do not assume that nesting means class membership.
- Keep 20 Newsgroups and Aesop as standalone example-data tools, outside the app. The app opens either through the same path field as any other dataset.
- Preview document count, lengths, label counts, and warnings before analysis. Reject unsafe archive entries, enforce compressed and expanded size limits, and report skipped unsupported, invalid, or empty files. Uploaded text is untrusted data, never code or instructions.

## 3. Filters before modelling

**Length.** Show a histogram of word counts and editable minimum and maximum, with both bounds optional. Report how many documents would be excluded by each rule, show sample rows, and allow undo/reset. When labels exist, show how exclusions affect each class.

**Unusual documents.** Default to **off**. Offer a preview based on high-dimensional text geometry: fit a small truncated SVD on sparse TF-IDF (the practical PCA-like option here), then rank documents by distance from a robust centre in that space. Start with an adjustable percentile rule that flags, for example, the most unusual 5%; do not discard anything until the user applies it. Don't use one standard deviation in every component or distance on the two-dimensional display. Either can discard useful rare topics. Make flagged examples inspectable and reversible. A global rule can also flag coherent small classes; show per-class counts when available.

**Sample caps.** Allow a maximum total number of documents, maximum documents per class, and maximum number of classes. Use the supplied labels (or explicitly selected category-folder labels) for class caps. Show included classes and per-class exclusions, use a reproducible seed, and keep labeled train/test assignments stable while filtering.

Applying filters creates a new analysis snapshot without deleting source files. Build the IMSTE baseline on a concatenation of TF-IDF and model document embeddings, each reduced independently to 50 SVD components by default and normalized to equal weight. Reuse the saved baseline in later rounds. Offer a TF-IDF-only option and require consent for hosted embedding. If labels are used for predictive evaluation, learn vocabulary and any distribution-dependent filter thresholds on training data only; report held-out coverage separately.

## 4. Separate analysis geometry and 2D display

1. Apply the length and unusual-document filters **before** modelling. On **Run IMSTE**, compute a 2D display layout of the included TF-IDF rows and render it in Plotly with pan, zoom, and selection. Keep the last complete map visible while a new layout runs. Put a horizontal legend centred below each map: click or double-click a group to isolate it, and click the isolated group again to restore the others. The browser always shows 2D points; their display coordinates are not used for clustering.
2. Show four manual **2D display controls**: number of minimum spanning trees (`n_msts`), gravity strength (`gravity_strength`), mean-shift iterations (`mean_shift_iterations`), and optimisation epochs (`n_epochs`). Add **Num tries** (default 20) for the 2D layout search, with a 60% separability and 40% occupancy objective; 1 uses the manual settings only. Display defaults: five trees, zero gravity, zero mean-shift iterations, and 60 epochs. Changing any of these controls redraws the display only. It must not change the analysis coordinates, cluster assignments, or question scores.
3. Add two separate collapsible panels. **Analysis IMSTE** controls the independent embedding for modelling, with **3 dimensions by default** and a configurable dimension count. Expose the analysis tree count, gravity strength, mean-shift iterations, epochs, and other supported IMSTE options separately from the display controls. **Clustering method** offers HDBSCAN (minimum cluster size, minimum samples, and cluster selection method) plus MST cut and Density tree (exact number of clusters and a minimum size per cluster). MST cut prefers long edges of the Euclidean minimum spanning tree while keeping a valid partition possible, and assigns every document. Density tree is the default for new runs; saved runs keep their method. It builds a rooted tree of nearest higher-density neighbors in the analysis embedding, with density given by the sum of inverse distances to all other documents. Compute exact distances in bounded blocks, floor near-zero distances, and break density ties by document index. Cut its longest feasible links using the same size and count guarantees as the MST method. Refuse an infeasible combination rather than silently reducing the count or the size floor. All methods use the analysis embedding, not the Plotly coordinates. Changing only clustering settings can reuse the analysis embedding.
4. Let the user switch **Color by** between cluster assignments and supplied labels, when labels exist. Join either coloring to the 2D map by stable document ID. Color choice changes presentation only. Show noise as a separate category and exclude it from discovery packets.
5. Place a **collapsible document panel** beside the map. With the panel open, hovering displays that document's full original text. Clicking opens it without locking the selection. Keep Plotly hover labels short. On a narrow screen, use a drawer.

## 5. Human review and semantic rounds

- After clustering, **Propose questions** opens the candidate bank for review before scoring the entire corpus. Automatic proposal, screening and merging use nearby clusters and within-cluster distinctions. When supplied labels exist, **Add questions for classes** uses labeled training examples to draft questions separately. The decision model receives only documents and questions, not labels.
- Review controls per question: **Promote** (prioritize for retention), **Demote** (lower priority without removing it), a **Use** switch (include or exclude it), and a pencil to change the wording or the evidence rule. Controls on the latest completed round queue changes for the next run without changing historical results. Keep the original revision and reason in the audit log. An edit creates a new question version; do not reuse the previous version's scores. Promotion does not silently bypass evidence checks or the feature cap. Show an explicit override if the user wants to pin a question despite screening concerns.
- Show current scores and supporting examples where available. Before each round, show the included document count, active questions, how many scores can be reused, and estimated new work. **Next** above the map starts the selected number of rounds (1 by default) and prepares the baseline, analysis embedding and clusters as needed. The sidebar groups corpus/display and discovery settings. **Review questions before scoring** pauses before full scoring; The same button becomes **Finish round** to apply the reviewed bank. With review off, complete the selected rounds without pausing. Publish each completed round separately; retain completed rounds on cancellation. Keep the candidate and used questions inspectable afterward.
- One round applies the revised bank, scores only new or changed document–question pairs, rebuilds the features and independent analysis embedding, and reclusters there. Do not propose another batch until the next run. It also updates the separate 2D display layout. Publish the completed map and bank together. Keep prior rounds available for comparison, with the same document IDs and separate cluster/label coloring in every view. An unchanged question keeps cached scores. A removed question drops out of the current matrix but stays in history.
- Show progress by phase and allow cancellation between work units; preserve the previous complete result and valid cached decisions. Export the configuration, bank revisions, features, cluster assignments, and both coordinate sets, identified as display and analysis.

## 6. Server and implementation order

Start with a local Python server, a browser UI, and a background job for long runs. Default to local Ollama; no document text leaves the machine in that mode. If a hosted model preset is selected, explain what text will leave the machine before model calls. Use dataset-local storage: `.sfd/` within a directory, or `.<archive-name>.sfd/` next to a ZIP. Find previous runs automatically; changed content starts a new snapshot and does not invalidate usable cached document–question pairs. Keep credentials server-side. Deleting a workspace leaves originals and shared scores alone. Hosted or multi-user deployment is a separate decision. Provide the three presets (Ollama, OpenAI, OpenRouter). For cloud providers select an environment key, an explicit session key, or a listed macOS Keychain entry. Save typed keys only to Keychain on explicit request. Keep them out of logs, exports and run state.

1. **Import and map:** Local path and ZIP validation, preview, length filtering, TF-IDF, IMSTE and a browsable Plotly map.
2. **Refine:** add unusual-document filtering, the four layout controls, cluster coloring, and a single reviewable discovery round.
3. **Compare and export:** iterate with caching, preserve round history, show question and model diagnostics, and export reproducible results.

## 7. Acceptance checks

- A flat unlabeled ZIP and a nested ZIP with partially labeled metadata both import, preview correctly, and produce a baseline map without any model call.
- On the 20 Newsgroups demo, length and outlier filters show affected rows and class counts where available, and resetting restores the original included set.
- Changing the 2D display controls leaves cluster assignments, analysis coordinates and scores unchanged. With the default analysis settings, the clustering method receives three coordinates per document, while Plotly receives two. Changing clustering settings reuses the analysis embedding.
- Color changes do not score documents. Hover reveals the full matching document in the open side panel, and a later hover replaces the displayed document.
- Promote, demote, remove, and edit a question before applying a round. Only a new or edited question triggers new scores for already cached documents. The previous map and bank remain inspectable.
- Adding labels does not change automatic question discovery; they remain available for display and class-question drafting.
- Cancelling a round leaves the baseline and prior completed rounds available, and restarting reuses valid cached scores.
