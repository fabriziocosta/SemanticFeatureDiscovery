# 20 Newsgroups demo

The adapter prefers the project's notebook-01 cache. If that cache is absent, it uses scikit-learn's official train/test splits and downloads the public dataset on first use. The sample contains at most ten training and four test posts per class, with headers, footers and quotes removed on an upstream fetch. The full corpus is not committed.

The labeled ZIP includes `metadata.csv` with relative paths, topic labels and the original split. The unlabeled ZIP excludes the metadata. The full dataset can also be imported as a separately prepared ZIP.
