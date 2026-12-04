# Example datasets

These optional tools generate normal ZIP files. The interactive app neither imports the tools nor knows which dataset produced a ZIP.

From the repository root:

```sh
python -m datasets news20 /path/to/news20.zip
python -m datasets aesop /path/to/aesop.zip
```

Then open the ZIP by path in the [interactive app](../apps/interactive-discovery/README.md). The app saves its cache beside the ZIP. The output must not already exist.

- [20 Newsgroups](news20/): a small example built from the official train/test split, using the notebook cache when available. Add `--unlabeled` to remove labels.
- [Aesop's Fables](aesop/data/README.md): 313 individual fables from Project Gutenberg, bundled for offline use.
