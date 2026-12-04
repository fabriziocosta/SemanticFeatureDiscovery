# Interactive Semantic Feature Discovery

A local browser studio for local text corpora. Open any collection of text documents, build a TF-IDF baseline and inspect a 2D map, then optionally generate and review questions before each semantic round. The app binds to localhost only; it is not a multi-user deployment.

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

1. Under **Local dataset**, enter the path to a folder of UTF-8 `.txt` or `.md` files, or to an equivalent ZIP on the same computer. Optionally provide a root `metadata.csv` with columns `path,label` and optional `title,split`. Select **Use category folders as labels** only if that matches your data.
2. Preview length, unusual-document and sample caps. All limits default to off. Choose either **Total** (including unlabeled rows) or **Per class** (labeled rows only). Both can be used with the separate maximum class count. Caps are deterministic with the sampling seed. Applying filters to an existing run creates a new workspace without deleting the original.
3. Build the baseline. Run clustering separately. Plotly displays a square 2D map with equal axis scaling; HDBSCAN sees independent analysis coordinates, 3D by default. **Redraw view only** and legend clicks do not trigger model requests. Clicking or double-clicking the centered legend isolates a group. Open the reader to see full text on hover, or click a point to pin it.
4. Under **Features**, select a model preset and click **Run**. Each click starts one round; by default it proposes and screens questions, scores them, and produces a new map without a pause. The question bank for each completed round is available from the Round menu.
5. Turn on **Review questions before scoring** to pause at the candidate bank. Expand a question to inspect its evidence rule and examples. Promote, demote, pin, remove, restore, edit, or accept a validated merge, then choose **Finish round**. An edit creates a new version, an ineligible question needs an explicit pin to bypass screening, and pins still count toward the cap. Cancel preserves the previous completed result and any reusable scores. Reopen a workspace to continue or export its snapshots without raw document text.

With labeled supervision, train and test rows are kept separate for question discovery and held-out classifier evaluation. Without supervision, reports show assigned fraction, cluster count, transition ARI, and per-question evidence coverage; these do not measure predictive success.

## Credentials and run files

**Ollama** is the default and does not send documents to a hosted model. OpenAI and OpenRouter require explicit consent before any hosted calls. In **API credentials**, choose environment, a session-only explicit key, or a listed macOS Keychain service. A key entered for the session is not written to disk. Saving a typed key is opt-in and uses macOS Keychain, not the experiment YAML, ZIP export, or browser storage.

Each dataset owns its generated data. A text folder uses `<dataset>/.sfd/`; a ZIP called `collection.zip` uses the sibling folder `.collection.zip.sfd/`. This location contains the workspace snapshots, vectorized data, embedding and clustering results, question artifacts, and shared `scores.sqlite`. Open the same source again to resume the latest saved map matching its contents. When documents or metadata change, the app creates a new workspace instead of showing stale coordinates; unchanged document–question scores can still be reused. Move the sidecar along with the dataset to preserve the work.

Removing a workspace does not remove the input files or the shared scores. To remove all generated data, stop the server and remove that dataset's sidecar. Older runs remain in their original location. The app-wide storage location (set with `--data-dir`) holds credential preferences and the list of recently opened dataset locations, not the caches for new datasets. Only use this local app with datasets and pre-existing sidecars you trust.
