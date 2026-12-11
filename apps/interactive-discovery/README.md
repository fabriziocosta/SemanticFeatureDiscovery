# Interactive Semantic Feature Discovery

A local browser studio for local text corpora. Open any collection of text documents, build a text baseline and inspect a 2D map, then optionally generate and review questions before each semantic round. The app binds to localhost only; it is not a multi-user deployment.

## Run it

From the repository root, in the same Python environment used by the notebooks:

```sh
python -m pip install -e .
python -m pip install -r apps/interactive-discovery/requirements.txt
python apps/interactive-discovery/server.py
```

Open **http://127.0.0.1:8765**. The first two commands install the app's dependencies if needed; Ollama is only needed when you choose the local profile and run discovery. Use `--port` to select a different port. To open a dataset at startup, append `--dataset /path/to/dataset` and open the URL printed by the server.

On macOS, after installing the dependencies, run `python apps/interactive-discovery/macos_launcher.py` with that same Python. This installs **Semantic Studio.app** on your Desktop. Double-click it to start Studio if it is not already running and open Safari. The launcher keeps the Python environment and repository paths used at installation. It does not start Studio at login or restart an active run. Startup logs for launcher-started servers are under `~/Library/Logs/SemanticStudio/`.

Optional example archives can be prepared separately with the [dataset tools](../../datasets/README.md). The app has no dataset-specific buttons or adapters.

## Workflow

1. Studio opens on setup. Choose **Local** or **Online**, then independently pick **Fast** or **Accurate**. Click **1. Select Dataset** to select a directory or dataset archive without leaving setup. **2. New or Previous** then offers **New run** or the dated runs for that dataset only. Starting fresh leaves older runs intact. You can also use the picker’s path field and **Select dataset** to go directly to a folder of UTF-8 `.txt` or `.md` files, or to an equivalent archive on the same computer. Optionally provide a root `metadata.csv` with columns `path,label` and optional `title,split`. Select **Use category folders as labels** only if that matches your data.
   The dataset picker opens in **Downloads** by default, or Home if Downloads isn’t available. Studio accepts local ZIP, TGZ and TAR.GZ datasets without unpacking them to disk.

2. Preview length, unusual-document and sample caps. All limits default to off. Choose either **Total** (including unlabeled rows) or **Per class** (labeled rows only). Both can be used with the separate maximum class count. Caps are deterministic with the sampling seed. Applying filters to an existing run creates a new workspace without deleting the original.
3. The right sidebar has separate **Data**, **Display**, and **Settings** cards. The square 2D plot fills the space between the left reader and right settings. It resizes automatically with the browser. At narrow widths the side panels flow below the map, and comparisons stack if the plots would be too small. The analysis embedding remains independent, 3D by default. See [Clustering methods](#clustering-methods) for the available tree cuts and settings. The hybrid baseline concatenates TF-IDF and document embeddings after separate SVDs and equal L2 normalization; the TF-IDF-only baseline uses the lexical block alone. Each gets up to 50 components by default. Both the map and the analysis reuse these same blocks and add two columns per active question in the current round. Removed or superseded questions do not enter the new map. Changing the component count, text baseline or its embedding model starts a fresh baseline on **Next**, preserving earlier maps. **Question weight (α)** in **Embedding** controls the blend after questions are available. Both blocks are normalized to equal RMS norm before weighting, so 0.5 gives them equal shares of average squared L2 norm and 0.9 gives the answers 90%. At zero the question columns have zero weight; at one the text columns have zero weight if answers vary. Neither setting drops columns. Click **Next** to apply the new weight without rebuilding the cached baseline. **Redraw map** and legend clicks do not call models. The cluster and label legends grow below each plot so all entries are visible without internal scrolling. Click a legend entry to isolate it, then click it again to restore the other groups; the map keeps its current zoom and position. Under **Display → 2D map method**, choose **UMAP** or **IMSTE** (default). UMAP exposes neighbors (15), minimum distance (0.1), and metric (Euclidean, Cosine or Manhattan). **Redraw map** applies the change to the current view without changing cluster assignments or rescoring questions. This choice does not change the separate analysis embedding. For IMSTE, the defaults are five spanning trees, zero gravity, zero mean-shift iterations, 60 epochs, and 20 tries. Set **Num tries** to 1 to use just the manual settings. The 2D search ranks layouts by 60% cluster separability (cross-validated balanced accuracy of 2D nearest neighbors on fixed cluster labels, excluding noise) and 40% map occupancy (IMSTE's spatial coverage score). If there are too few usable clusters, it ranks by occupancy alone. This changes the view, not the analysis embedding or cluster assignments. The **Palette** dropdown changes colors on both the main map and its comparison without recomputing either. It remembers the last palette in your browser. The map toolbar’s **Marker outline** selector switches between none, white, and black without recomputing either plot. Open the reader, or click a point to open it. It follows whichever point you hover over.
4. Click **Next** above the map. The first click automatically applies the filters, builds the baseline, and prepares the analysis embedding and clusters. Later clicks reuse them when the settings match. Then it proposes and screens questions, scores them, and publishes a new map. Use the number beside **Next** to run 1–20 rounds in sequence (default 1). Each round uses the previous round’s result and saves its own map. Draft questions appear in **Questions** during generation and stay inspectable during scoring. **Clusters** shows untitled groups as soon as clustering finishes; titles arrive later. While discovery runs, **Redraw map** can generate a preview from the saved round’s features and the current Display settings. It does not modify the running round or its saved coordinates. With question review on, each round pauses for **Finish round**; the remaining rounds resume afterward. Cancel keeps completed rounds. Applying different filters starts a new snapshot and preserves the earlier run. On multi-round runs, a top bar counts completed rounds. Below it, the phase bar counts completed phases and the step bar shows progress and an ETA for the current step when available.
5. Turn on **Review questions before scoring** if you want to pause after generation. Use **Add question** to queue a yes/no question, even before the first round. Supply an evidence rule or use the default. Use each question’s switch to include or exclude it, and the pencil to edit it. **Rewrite with AI** sends only the draft question and evidence rule to the selected generator and previews the proposed wording in the editor. Nothing is saved until you accept it. You can also promote, demote, pin, or accept a validated merge. On the latest completed round, the switch and pencil queue changes for the next run without altering the saved map. Click **Finish round**, in the same place above the map, to use the reviewed bank. The Round menu lets you inspect questions from completed rounds. Cancel preserves the previous completed result and reusable scores.

Document vectors use the chosen preset’s embedder. Long documents are split into bounded chunks, then averaged. Hosted embedding requires explicit consent. The vocabulary and both SVDs are fitted on the included documents. Automatic discovery does not read class labels. Reports show assigned fraction, cluster count, transition ARI, and per-question evidence coverage. Imported train/test splits are still used to keep test documents out of class-question prompts.

## Keep discovering structure

The default three proposal packets now cover three sources: a neighboring cluster boundary, a distinction inside a cluster, and a blind spot in the current questions. Boundary priority favors neighboring groups with similar bank profiles, but rotates to different edges. Within-cluster packets hold the broad topic fixed. For blind spots, Studio predicts the saved lexical/document-embedding reference from the current question bank on proposal rows, subtracts that prediction, and looks for subgroups in the remaining signal. No blind-spot packet is possible before the bank has meaningful scores. If a source has no usable contrast, another can use its slot; lower budgets rotate the starting source.

Each contrast is fixed before generation. Studio fits two small models on separate calibration documents: the full retained question bank, and that bank plus the proposed question. It requires an improvement of at least 0.025 in class-balanced log loss on validation documents not used for that round's prompts or calibration. Both sides must have assessable evidence, and the answer difference must point in the same direction on calibration and validation. An unanswerable question cannot pass by treating missing evidence as a No. New questions are checked against previously validated additions in the same round, too. These are checks on local distinctions, not an independent test of all results across many rounds.

Round details report which packet types were used and how many proposed distinctions validated and entered the bank. Manual review can override the automatic choice. If the bank and settings are unchanged, Studio saves the attempt and reuses the map. A multi-round batch pauses after three consecutive rounds without new validated questions entering the bank; **Next** lets you resume deliberately. Check the bank cap if distinctions validate but are not kept. Studio always discovers from the clusters. Supplied labels are still available for **Add questions for classes** and **Color by → Label**. Existing maps and saved evaluation results are unchanged.

## Credentials and run files

**Ollama** is the default and does not send documents to a hosted model. OpenAI and OpenRouter require explicit consent before any hosted calls. Choose **Online** on the setup screen and select **OpenAI** or **OpenRouter**. Open **API credentials** to apply a key source, and explicitly allow online calls before starting a round. The sliders icon in the workspace header returns to setup without closing your current workspace. Local Fast uses Gemma E4B and Kev 0.8B; Local Accurate uses Gemma 12B and Kev 9B and defaults to one scoring worker. Both online tiers use Jev via OpenRouter for decisions. Online Accurate swaps Luna for Sol for question generation. Choosing OpenAI for writing and embeddings requires credentials for both OpenAI and OpenRouter; choosing OpenRouter uses one key for all three roles. Local Fast uses Qwen3 Embedding 0.6B, and Local Accurate uses EmbeddingGemma 2 (740M), for both document and question embeddings. Switching between them starts a new hybrid baseline on Next, preserving the previous run. Online tiers retain the same embedder within each provider. Tier names describe a model choice, not a measured accuracy guarantee. Ollama needs no key. For hosted providers, choose an environment variable, a session-only key, or a listed macOS Keychain service. A key entered for the session is not written to disk. Saving a typed key is opt-in and uses macOS Keychain, not the experiment YAML, ZIP export, or browser storage.

Each dataset owns its generated data. A text folder uses `<dataset>/.sfd/`; a ZIP called `collection.zip` uses the sibling folder `.collection.zip.sfd/`. This location contains the workspace snapshots, vectorized data, embedding and clustering results, question artifacts, plus shared score and document-embedding caches. Open the same source again to resume the latest saved map matching its contents. When documents or metadata change, the app creates a new workspace instead of showing stale coordinates; unchanged document–question scores can still be reused. Move the sidecar along with the dataset to preserve the work.

Removing a workspace does not remove the input files or the shared scores. To remove all generated data, stop the server and remove that dataset's sidecar. Older runs remain in their original location. The app-wide storage location (set with `--data-dir`) holds credential preferences and the list of recently opened dataset locations, not the caches for new datasets. Only use this local app with datasets and pre-existing sidecars you trust.


## Title clusters

The progress strip separates the step number from the work counts: comparisons and draft questions during proposal, questions and documents during scoring, and clusters while inducing titles. Finished rounds report how many documents, clusters and questions they contain. Click the circled **i** beside the status to see the live nested breakdown: the full round and step sequences with the active items highlighted, plus a description of the current operation. It estimates the end of the step from measured progress or previous timings, the end of the round from comparable completed steps, and the end of the batch from comparable completed rounds. Times are approximate and include a local finish time. Missing timing data and manual review pauses are not guessed.

After each semantic round, Studio automatically titles the clusters as soon as the new map is saved. Set the number of examples under **Features**. If the model fails, use **Retry titles** in the status strip. There is no separate action to title a normal round. The selected generation model sees a short summary of the questions the cluster generally answers yes or no, plus the chosen number of distinct documents nearest its centroid in the semantic feature space (five by default). For each title it also sees the strongest differences in assessable yes rates compared with the other clusters, and recently used titles. If it repeats a title (ignoring case and punctuation), Studio retries against the specific conflicting cluster. If it still cannot find a distinct title, the map uses the cluster number and the profile says “No distinct title found.” It does not receive supplied class labels or source titles. In the **Cluster profiles** panel, inspect yes, no and insufficient-evidence probability shares, missing decisions, and the representative documents. Noise points are not titled. The legend below the plot shows cluster numbers, colors, and full titles together in a responsive grid. Click a cluster to isolate it and again to restore all points. Titles are saved with that round and do not affect clustering, features, or predictions. Hosted generation follows the same consent and credential settings as discovery.


## Code map and tests

- Start at `Studio._perform` in `server.py` to follow **Next**: build or load the baseline, prepare analysis, prepare the question review, score and save the completed map, then title its clusters. Each step that writes artifacts or publishes workspace state does so explicitly. A title failure leaves the saved round intact.
- Start at `propose` in `engine.py` to follow question discovery: plan contrasts, generate candidates, screen or validate them, and suggest merges. This produces a review proposal, not a new map. `exploration.py` owns the unsupervised packet scheduler and held-out checks.
- The browser tracks both workspace identity and request order. On switching workspaces it clears the old view, and a delayed response cannot update the new workspace even when the same workspace ID is reopened.
- Run `python -m pytest -q` from the repo root. For the optional browser regressions in `tests/test_studio_browser.py`, install Playwright and Chrome or Chromium. The tests use a temporary local server and do not open personal datasets or call hosted models. Set `SFD_CHROME_PATH` if your browser is in a nonstandard location.

### Add questions for classes

For a labeled dataset, **Add questions for classes** generates up to three questions per class by default (choose 1–8). The selected writing model receives a bounded sample of typical training documents from the target class and nearby and other classes for contrast. Studio uses the full eligible training sample to pick examples and never uses the held-out split for these prompts. Questions must be answerable from document text without knowing a class label. Duplicate wording and drafts without correctly sided citations are skipped. The questions appear in the bank for review or the next round; existing maps are not changed. The normal question cap still applies when scoring.

## Versioning

For every Studio change, bump the patch version in `src/semantic_feature_discovery/_version.py`
unless releasing a new minor or major version, and record the change in the changelog.
The running version is shown in the Studio header.

### Clustering methods

All methods cluster the **analysis embedding**, not the 2D display. New runs
default to **Density tree (hierarchical, local density)**; saved workspaces keep
their chosen method and saved maps are not recomputed.

| Method | How it works |
| --- | --- |
| **Density tree (hierarchical, local density)** (default) | Density is the sum of inverse distances to the nearest 64 other documents, or all others when fewer are available. Local parent queries are followed by a rank-partitioned search over higher-density points, so the tree can link distant groups. A coarse-to-fine cut then splits the tree. |
| **Density tree (hierarchical)** | Uses the same parent search and coarse-to-fine cut, but estimates global density by summing nearby contributions exactly and grouping far-away contributions. |
| **Density tree** | Uses exact all-document inverse-distance density through 2,048 points. Above that, it uses 64-neighbor density and exact rank-partitioned parent search. It cuts the full tree directly. |
| **MST cut** | Cuts long edges of the Euclidean minimum spanning tree; it does not estimate density. |
| **HDBSCAN** | Finds groups from density, can leave documents unassigned, and does not take a fixed cluster count or round increment. |

Density-tree methods floor very small distances and break density ties by row
index so there is one root. Both hierarchical methods use approximate search for
some nonlocal parents, but edge lengths are actual Euclidean distances.
The local-density default avoids estimating distant density contributions; it
can change the density ranking and resulting clusters, especially for small
dense pockets. Speed depends on the data and dimensionality.

For tree methods, set **Number of clusters** and **Minimum cluster size**.
Every document is assigned; infeasible count/size combinations are reported
rather than silently relaxed. **Cluster increment** can raise the target
across rounds (e.g. 5, 7, 9 when starting at 5 with increment 2); review pauses
preserve the schedule. Changing only clustering can reuse the analysis
embedding.

### Shortlist scoring

In **Settings → Document scoring**, choose **Hybrid shortlist** (the default), **Lexical
shortlist**, or **Exhaustive**. A TF-IDF-only baseline uses the lexical shortlist
instead of hybrid. Each question is projected through the
document baseline's fitted TF-IDF and SVD. Hybrid also embeds the question with
the baseline's embedding model, applies the same semantic SVD, and combines the
two normalized cosine scores with the **Semantic share of ranking** (default
0.5). If the lexical query has no terms in the fitted vocabulary, lexical
retrieval skips it and hybrid falls back to semantic similarity.

Only the top K per question go to the existing decision model. Questions with
overlapping shortlists can still be batched for the same document. Unchecked
pairs contribute zero to the map but are marked **Not checked** in the reader
and retained as a `checked` mask in the exported frame. Question discovery's
held-out validation is unchanged. For a run without a baseline embedding
model, select **Text baseline → TF-IDF only** and **Lexical shortlist**. That
baseline also skips embedding-based question merge suggestions. Changing the
baseline starts a new saved run; adjusting the shortlist does not.

To compare modes, build a hybrid baseline and complete an exhaustive round on
a manageable data sample, then run:

```sh
python apps/interactive-discovery/benchmark_shortlists.py \
  --root /path/to/workspaces --workspace WORKSPACE_ID --round 1 --top-k 50 100 500
```

Use `--allow-hosted` only if the run used a hosted embedding provider and you
want to send the questions to it. The benchmark does not make new decision
calls. It reports recall of exhaustive yes decisions (yes probability ≥ 0.5),
confirmed yeses per shortlisted pair, and missing exhaustive decisions.
These are retrieval metrics, not measures of the decision model's accuracy.
