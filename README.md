# Semantic Feature Discovery

Build interpretable representations of text by giving each feature a question a person can read. A generative model proposes questions. An efficient decision model scores each document, and those scores become coordinates for classification, clustering or exploration.

## Research direction

- **Supervised:** discover questions that distinguish known classes and help explain where predictions fail.
- **Unsupervised:** use document geometry and iterated minimum spanning trees to choose which clusters to compare and which internal distinctions to explore. Rescore and recluster as the question vocabulary improves.
- **Feature selection:** rank questions by validated usefulness, reliability and redundancy under a user-set cap (100 by default). Screen candidates on a sample before paying to score the full corpus.

See the [white paper](docs/white-paper.md) for the full proposal, evaluation design and reusable prompts.

## First experiment: 20 Newsgroups

Start in `notebooks/`. Run 00 and 01 first; notebooks 05 and 06 are alternatives to running 02–04 separately:

| Notebook | Output |
| --- | --- |
| [00 · Configuration](notebooks/00_configure_experiment.ipynb) | Write one YAML configuration with an optional maximum class count and a per-class sample cap (100 by default). Set `max_classes` to null for all 20 classes and the per-class cap to null for all posts in the selected classes. |
| [01 · Prepare](notebooks/01_prepare_news20.ipynb) | Cached text, document IDs, official split labels and sparse TF–IDF vectors. The vectorizer is fitted on training data only. |
| [02 · Embedding and clustering](notebooks/02_embedding_clustering.ipynb) | HDBSCAN groups in configurable IMSTE coordinates (3D by default), a separate 2D view, and an inlier-only assignment table for discovery. |
| [03 · Discover questions](notebooks/03_discover_questions.ipynb) | Ranked IMSTE comparisons, sampled document IDs and roles, and, in live mode, separate question banks for between- and within-cluster contrasts. |
| [04 · Decision features and embedding](notebooks/04_decision_features_embedding.ipynb) | Cached applicability and product features, a cost estimate before scoring, and matched cluster/class plots of one embedding. |
| [05 · Iterative semantic feature discovery](notebooks/05_iterative_feature_discovery.ipynb) | A TF–IDF baseline plus three discovery and reclustering rounds, with 2D maps and Adjusted Rand Index (ARI) against the true training labels. |
| [06 · Supervised iterative feature discovery](notebooks/06_supervised_iterative_feature_discovery.ipynb) | Use training-class confusions to discover features, with Random Forests evaluated on the untouched official test split. |

The clustering notebooks share one HDBSCAN configuration. Existing HDBSCAN snapshots still resolve to their cached files.

The notebooks use [20 Newsgroups](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html). The active YAML is `runs/experiment.yaml`; `SFD_CONFIG` can point at a saved snapshot. Each configuration writes its own run directory. Cached documents, vectors, clusters, and model outputs stay local under `data/cache/` and `runs/`. The source data is not redistributed with the project.

Use the same Python 3.10+ environment for installing the project and selecting the notebook kernel:

~~~sh
python -m pip install -e '.[notebooks,test]'
python -m pytest
~~~

## OpenAI generation and scoring

[GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) proposes questions using the Responses API. Notebook 03 loads a domain-general [YAML strategy](prompts/question_discovery.yaml) and sends sampled posts to OpenAI by default. Set `OPENAI_API_KEY` in the environment; set `discovery.run_live: false` in notebook 00 for plan-only mode. Generation is capped by the notebook's pair and question budgets.

The scorer uses [GPT-6 Luna through the Decisions API](https://developers.openai.com/api/docs/guides/decisions), with several questions per document. It preserves yes, no and insufficient-evidence probabilities as separate entries and caches scores locally. Identical scoring inputs share one request and retain separate output rows. Refusals are missing values. The outputs are model probabilities, not human-calibrated probabilities.

The initial supervised command uses disjoint training samples for question generation and ranking. Test documents are not scored unless requested. It prints a request plan by default:

~~~sh
python -m experiments.news20
python -m experiments.news20 --run --candidates 12 --cap 100 --test-per-class 2
~~~

Notebook 03's unsupervised banks are scored by notebook 04. Notebook 00 controls each phase's API opt-in; both live phases are enabled in the example configuration.

Notebook 04 is a live run by default and scores every retained inlier, reusing cached answers. Set `SFD_RUN_OPENAI=0` for cache-only operation or `SFD_MAX_DOCUMENTS` for a smaller run. Its cost estimate includes a whole-dataset scenario for comparison; it does not submit the test set. Set model and layout options in notebook 00. The offline cost estimate is for the configured dataset; choose the full dataset setting to price that experiment.

## Scikit-learn interface

- `ClusterDiscovery.fit(X)` builds the training reference geometry and clustering. Inspect `embedding_`, `labels_`, and `probabilities_`; there is no implicit prediction rule for new documents.
- `QuestionFeatureTransformer(questions=bank)` freezes a supplied bank in `fit` and returns a numeric feature matrix from `transform`. Each question yields two columns, applicability and product. `get_feature_names_out()` reports their stable names. Swap the decision backend by supplying a factory.
- `SemanticFeatureDiscoveryTransformer` runs one discovery round and selects the bank in `fit`. Pass labels for supervised discovery or omit them for HDBSCAN-based discovery. `transform` only scores the fitted bank; it does not recluster or generate questions. Internal screening excludes prompt examples, but is not an external evaluation of the learned geometry.

- `IterativeSemanticFeatureDiscovery` takes configured embedder and clusterer objects. Both are cloned for the lexical baseline and every update. Use `history_` for training layouts, labels and question banks; `transform` scores new documents with the final bank only.

```python
from imste import IteratedMinimumSpanningTreeEmbedder
from sklearn.cluster import HDBSCAN
from semantic_feature_discovery.iterative import IterativeSemanticFeatureDiscovery

estimator = IterativeSemanticFeatureDiscovery(
    embedder=IteratedMinimumSpanningTreeEmbedder(n_components=3, random_state=42),
    clusterer=HDBSCAN(min_cluster_size=12, min_samples=5),
    n_iter=3,
)
X_train = estimator.fit_transform(train_posts)
X_test = estimator.transform(test_posts)
```

Set `supervision="supervised"` on the iterative transformer and call
`estimator.fit_transform(train_posts, train_labels)` to enable class-guided
discovery. Out-of-fold Random Forest predictions prioritise confusing class pairs. Discovery
uses a fixed training screening split not shown in prompts, and ranks questions
as two-column blocks. By default, the iterative transformer remains
unsupervised and ignores `y`; `transform` never needs labels in either mode.

Notebook 05 keeps a lexical anchor so points left unassigned by one round can rejoin later. It reuses per-document/question score caches and saves the maps and metrics for every completed round. ARI is reported with noise grouped, on each round's inliers and on the same documents assigned in every round; these are descriptive training metrics, not a held-out test result.

Notebook 02 uses `ClusterDiscovery`; notebook 04 uses `QuestionFeatureTransformer` to turn saved decision distributions into one two-column-per-question representation.

## Licence

Project code and documentation are available under the [MIT License](LICENSE). This does not change the terms of any external data or dependencies.
