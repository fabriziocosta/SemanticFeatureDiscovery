# 20 Newsgroups

This adapter reads the full official train and test splits from scikit-learn, downloading the public dataset only if it is not already cached. It removes headers, footers and quoted replies, and skips posts left empty by that cleanup. It does not sample or cap the classes. The ZIP is generated locally and is not committed.

The labeled ZIP includes `metadata.csv` with relative paths, topic labels and the original split. Use `--unlabeled` to leave out the metadata.
