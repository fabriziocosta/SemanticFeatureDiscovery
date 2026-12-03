# Semantic Feature Discovery

Build interpretable representations of text by giving each feature a question a person can read. A generative model proposes questions. An efficient decision model scores each document, and those scores become coordinates for classification, clustering or exploration.

## Research direction

- **Supervised:** discover questions that distinguish known classes and help explain where predictions fail.
- **Unsupervised:** use document geometry and iterated minimum spanning trees to choose which clusters to compare and which internal distinctions to explore. Rescore and recluster as the question vocabulary improves.
- **Feature selection:** rank questions by validated usefulness, reliability and redundancy under a user-set cap (100 by default). Screen candidates on a sample before paying to score the full corpus.

See the [white paper](docs/white-paper.md) for the full proposal, evaluation design and reusable prompts.

## First experiment: 20 Newsgroups

Start in `notebooks/` and run these in order:

| Notebook | Output |
| --- | --- |
| [01 · Prepare](notebooks/01_prepare_news20.ipynb) | Cached text, document IDs, official split labels and sparse TF–IDF vectors. The vectorizer is fitted on training data only. |
| [02 · Embedding and clustering](notebooks/02_embedding_clustering.ipynb) | Density groups in configurable IMSTE coordinates (3D by default), a separate 2D view, and an inlier-only assignment table for discovery. |
| [03 · Discover questions](notebooks/03_discover_questions.ipynb) | Ranked IMSTE comparisons, sampled document IDs and roles, and, in live mode, separate question banks for between- and within-cluster contrasts. |
| [04 · Decision features and embedding](notebooks/04_decision_features_embedding.ipynb) | Cached decision vectors, a cost estimate before scoring, and matched cluster/class plots for the product and two-channel feature spaces. |

The notebooks use [20 Newsgroups](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html). Cached documents, vectors, clusters, and model outputs stay local under `data/cache/` and `runs/`. The source data is not redistributed with the project.

Install on Python 3.10 or newer and select that environment as the notebook kernel:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks,test]'
python -m pytest
~~~

## OpenAI generation and scoring

[GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) proposes questions using the Responses API. Notebook 03 loads a domain-general [YAML strategy](prompts/question_discovery.yaml) and only sends sampled posts when live mode is enabled. Set `OPENAI_API_KEY` in the environment, then set `SFD_RUN_OPENAI=1` or turn on `RUN_OPENAI` in the notebook. Generation is capped by the notebook's pair and question budgets.

The scorer uses [GPT-6 Luna through the Decisions API](https://developers.openai.com/api/docs/guides/decisions), with several questions per document. It preserves yes, no and insufficient-evidence probabilities as separate entries and caches scores locally. Refusals are missing values. The outputs are model probabilities, not human-calibrated probabilities.

The initial supervised command uses disjoint training samples for question generation and ranking. Test documents are not scored unless requested. It prints a request plan by default:

~~~sh
python -m experiments.news20
python -m experiments.news20 --run --candidates 12 --cap 100 --test-per-class 2
~~~

Notebook 03's unsupervised banks are candidates for a later screening and scoring notebook. Neither protocol sends documents or incurs API costs by default.

Notebook 04 is a live run by default and scores every retained inlier, reusing cached answers. Set `SFD_RUN_OPENAI=0` for cache-only operation or `SFD_MAX_DOCUMENTS` for a smaller run. Its cost estimate includes a whole-dataset scenario for comparison; it does not submit the test set. Replace the decision backend or layout adapter in the configuration cell.

## Licence

Project code and documentation are available under the [MIT License](LICENSE). This does not change the terms of any external data or dependencies.
