# Interactive Semantic Feature Discovery

A local browser studio for ZIP corpora. Open any collection of text documents, build a TF-IDF baseline and inspect a 2D map, then optionally generate and review questions before each semantic round. The app binds to localhost only; it is not a multi-user deployment.

## Run it

From the repository root, in the same Python environment used by the notebooks:

```sh
python -m pip install -e .
python -m pip install -r apps/interactive-discovery/requirements.txt
python apps/interactive-discovery/server.py
```

Open **http://127.0.0.1:8765**. The first two commands install the app's dependencies if needed; Ollama is only needed when you choose the local profile and run discovery. Set `--port` or `--data-dir` to override the defaults.

The demo catalog is in [`datasets/`](../../datasets/), not in the app. **20 Newsgroups** provides labeled and unlabeled ZIPs; the labeled demo keeps the official split. **Aesop’s Fables** contains 313 individual unlabeled fables from [Project Gutenberg](https://www.gutenberg.org/ebooks/21).

## Workflow

1. Upload a text ZIP or load a demo. Optionally provide a root `metadata.csv` with columns `path,label` and optional `title,split`. Select **Use category folders as labels** only if that matches your data.
2. Preview length, unusual-document and sample caps. All limits default to off. Caps are deterministic with the sampling seed; class caps apply to labeled rows, while the overall cap also includes unlabeled rows. Applying filters to an existing run creates a new workspace without deleting the original.
3. Build the baseline. Run clustering separately. Plotly displays 2D; HDBSCAN sees independent analysis coordinates, 3D by default. **Redraw view only** and legend clicks do not trigger model requests. Clicking or double-clicking the centered legend isolates a group. Open the reader to see full text on hover, or click a point to pin it.
4. Select a model preset and propose questions. Expand a question to inspect its evidence rule and examples. Review, promote, demote, pin, remove, restore, edit, or accept a validated suggested merge. A manual edit creates a new version; an ineligible question needs an explicit pin to bypass screening. Pins still count towards the cap.
5. **Apply bank and run next round** requests new scores only for cache misses, rebuilds both views and clusters, and saves the completed round. **Auto-run rounds** explicitly bypasses subsequent manual pauses. Cancel preserves the previous complete result and completed score-cache entries. Reopen a workspace to continue, or export its snapshots without raw document text.

With labeled supervision, train and test rows are kept separate for question discovery and held-out classifier evaluation. Without supervision, reports show assigned fraction, cluster count, transition ARI, and per-question evidence coverage; these do not measure predictive success.

## Credentials and run files

**Ollama** is the default and does not send documents to a hosted model. OpenAI and OpenRouter require explicit consent before any hosted calls. In **API credentials**, choose environment, a session-only explicit key, or a listed macOS Keychain service. A key entered for the session is not written to disk. Saving a typed key is opt-in and uses macOS Keychain, not the experiment YAML, ZIP export, or browser storage.

Files are saved under `runs/interactive-discovery` by default. Deleting a workspace deletes its stored artifacts; snapshots from the same source share the decision cache until the last snapshot is removed. Starting the local server does not expose it to the network. If the app needs to be shared later, plan authentication, multi-user storage isolation and upload retention before changing that.
