# Semantic Feature Discovery

Learn interpretable document representations from questions. A generative model proposes questions; an efficient decision model scores each document; the resulting scores become features for classification, clustering or exploration.

The [white paper](docs/white-paper.md) describes supervised and unsupervised discovery, how iterated minimum spanning trees prioritise comparisons between and within clusters, and a user-configurable cap on active features (100 by default).

## First milestone

Build a small, reproducible pipeline on a public text corpus:

1. Start with a fixed set of questions and an interchangeable decision scorer.
2. Score a development sample and rank features for utility, reliability and redundancy under the feature cap.
3. Score only the selected questions across the corpus and export the feature matrix with question provenance.
4. Use this as a baseline before testing iterative question generation and multilevel IMSTE.

This repository is a starting point; the pipeline is not implemented yet.
