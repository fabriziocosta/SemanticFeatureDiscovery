# Demo datasets

The app reads the dataset catalog and treats its entries as ZIP uploads. Add a new adapter in its own directory and register it in `catalog.py`; no analysis or UI changes are needed.

- [20 Newsgroups](news20/): a small demo built from the official split, using the notebook cache when available.
- [Aesop's Fables](aesop/data/README.md): 313 individual fables from Project Gutenberg, bundled for offline use.
