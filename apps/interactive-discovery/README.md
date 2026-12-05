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

Optional example archives can be prepared separately with the [dataset tools](../../datasets/README.md). The app has no dataset-specific buttons or adapters.

## Workflow

1. Click **Browse** to navigate to a directory or ZIP. You can also use the picker’s path field and **Open dataset** to go directly to a folder of UTF-8 `.txt` or `.md` files, or to an equivalent ZIP on the same computer. Optionally provide a root `metadata.csv` with columns `path,label` and optional `title,split`. Select **Use category folders as labels** only if that matches your data.
2. Preview length, unusual-document and sample caps. All limits default to off. Choose either **Total** (including unlabeled rows) or **Per class** (labeled rows only). Both can be used with the separate maximum class count. Caps are deterministic with the sampling seed. Applying filters to an existing run creates a new workspace without deleting the original.
3. Set **Corpus and display** and **Discovery settings** on the right. Plotly displays a full-width 2D map with equal axis scaling; Clustering uses an independent analysis embedding, 3D by default. Under **Clustering → Method**, choose **MST cut** and enter the number of clusters and minimum documents per cluster, then click **Next**. It prefers cutting the longest edges of the Euclidean minimum spanning tree while keeping both constraints feasible and assigning every document. A minimum of 1 leaves sizes unconstrained; Studio reports when the tree cannot satisfy both settings. HDBSCAN remains available for density-based clustering with noise. The default **Baseline representation** concatenates TF-IDF and document embedding blocks after separate SVDs and equal L2 normalization. Each block gets 50 components by default, or fewer on small datasets. Use **TF-IDF only** for a baseline without model calls. Both the map and analysis reuse the saved baseline; later rounds blend it with their question scores. Changing the representation, component count, or hybrid embedder starts a new run on **Next**, preserving earlier maps. **Redraw map** and legend clicks do not call models. In **Display**, **Num tries** defaults to 10; 1 uses just the manual settings. The 2D search ranks layouts by 60% cluster separability (cross-validated balanced accuracy of 2D nearest neighbors on fixed cluster labels, excluding noise) and 40% map occupancy (IMSTE's spatial coverage score). If there are too few usable clusters, it ranks by occupancy alone. This changes the view, not the analysis embedding or cluster assignments. The map toolbar’s **Marker outline** selector switches between none, white, and black without recomputing either plot. Open the reader, or click a point to open it. It follows whichever point you hover over.
4. Click **Next** above the map. The first click automatically applies the filters, builds the baseline, and prepares the analysis embedding and clusters. Later clicks reuse them when the settings match. Then it proposes and screens questions, scores them, and publishes one new map. Applying different filters starts a new snapshot and preserves the earlier run. During multi-phase jobs, the upper progress bar counts completed phases, while the lower bar shows progress and an ETA for the current step when available.
5. Turn on **Review questions before scoring** if you want to pause after generation. Use each question’s switch to include or exclude it, and the pencil to edit it. You can also promote, demote, pin, or accept a validated merge. On the latest completed round, the switch and pencil queue changes for the next run without altering the saved map. Click **Finish round**, in the same place above the map, to use the reviewed bank. The Round menu lets you inspect questions from completed rounds. Cancel preserves the previous completed result and reusable scores.

Document vectors use the chosen preset’s embedder. Long documents are split into bounded chunks, then averaged. Hosted embedding requires explicit consent. With labeled supervision, the vocabulary and both SVDs are fitted on training rows only, and train and test rows are kept separate for question discovery and held-out classifier evaluation. Without supervision, reports show assigned fraction, cluster count, transition ARI, and per-question evidence coverage; these do not measure predictive success.

## Credentials and run files

**Ollama** is the default and does not send documents to a hosted model. OpenAI and OpenRouter require explicit consent before any hosted calls. Choose a provider under **API credentials** and click **Apply** to select it for the next run. Ollama needs no key. For hosted providers, choose an environment variable, a session-only key, or a listed macOS Keychain service. A key entered for the session is not written to disk. Saving a typed key is opt-in and uses macOS Keychain, not the experiment YAML, ZIP export, or browser storage.

Each dataset owns its generated data. A text folder uses `<dataset>/.sfd/`; a ZIP called `collection.zip` uses the sibling folder `.collection.zip.sfd/`. This location contains the workspace snapshots, vectorized data, embedding and clustering results, question artifacts, plus shared score and document-embedding caches. Open the same source again to resume the latest saved map matching its contents. When documents or metadata change, the app creates a new workspace instead of showing stale coordinates; unchanged document–question scores can still be reused. Move the sidecar along with the dataset to preserve the work.

Removing a workspace does not remove the input files or the shared scores. To remove all generated data, stop the server and remove that dataset's sidecar. Older runs remain in their original location. The app-wide storage location (set with `--data-dir`) holds credential preferences and the list of recently opened dataset locations, not the caches for new datasets. Only use this local app with datasets and pre-existing sidecars you trust.


## Title clusters

After each semantic round, Studio automatically titles the clusters as soon as the new map is saved. Set the number of examples under **Features**. If the model fails, use **Retry titles** in the status strip. There is no separate action to title a normal round. The selected generation model sees a short summary of the questions the cluster generally answers yes or no, plus the chosen number of distinct documents nearest its centroid in the semantic feature space (five by default). It does not receive supplied class labels or source titles. In the **Cluster profiles** panel, inspect yes, no and insufficient-evidence probability shares, missing decisions, and the representative documents. Noise points are not titled. The legend below the plot shows cluster numbers, colors, and full titles together in a responsive grid. Click a cluster to isolate it and again to restore all points. Titles are saved with that round and do not affect clustering, features, or predictions. Hosted generation follows the same consent and credential settings as discovery.
