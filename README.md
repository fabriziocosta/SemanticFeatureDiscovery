# Semantic Feature Discovery

Build interpretable representations of text by giving each feature a question a person can read. A generative model proposes questions. An efficient decision model scores each document, and those scores become coordinates for classification, clustering or exploration.

## Research direction

- **Supervised:** discover questions that distinguish known classes and help explain where predictions fail.
- **Unsupervised:** use document geometry and iterated minimum spanning trees to choose which clusters to compare and which internal distinctions to explore. Rescore and recluster as the question vocabulary improves.
- **Feature selection:** rank questions by validated usefulness, reliability and redundancy under a user-set cap (100 by default). Screen candidates on a sample before paying to score the full corpus.

See the [white paper](docs/white-paper.md) for the full proposal, evaluation design and reusable prompts.

## First experiment: 20 Newsgroups

The [baseline notebook](notebooks/00_20newsgroups_baseline.ipynb) compares TF–IDF with a small, fixed bank of lexical question indicators. It uses the official train/test split and ranks the questions on a separate development set. It runs locally without an API key. LLM-generated questions, semantic scoring and the IMSTE loop are planned, not implemented in this notebook.

From the repository root, with Python 3.10 or newer:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebooks.txt
jupyter nbconvert --to notebook --execute notebooks/00_20newsgroups_baseline.ipynb --output-dir /tmp
~~~

The dataset is fetched and cached by scikit-learn on the first run; it is not included in the repository. See the [dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) for its provenance and loader options.

## Licence

Project code and documentation are available under the [MIT License](LICENSE). This does not change the terms of any external data or dependencies.
