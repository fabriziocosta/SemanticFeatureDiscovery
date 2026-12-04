"""20 Newsgroups demo archives using the official dataset splits."""
import csv
import io
import zipfile

def news20_zip(*, labeled=True):
    """Use the official train/test split, preferring notebook 01's local cache."""
    from pathlib import Path
    from semantic_feature_discovery.cache import load_documents
    cache = Path(__file__).resolve().parents[2] / "data/cache/news20-tfidf-v2-all-classes-20-per-class-b1be9f76af"
    pack = {}
    for split in ("train", "test"):
        if (cache / f"{split}.jsonl").is_file():
            rows = load_documents(cache, split)
        else:
            from sklearn.datasets import fetch_20newsgroups
            data = fetch_20newsgroups(subset=split, remove=("headers", "footers", "quotes"))
            rows = [{"id": str(i), "text": t, "label": data.target_names[k]}
                    for i, (t, k) in enumerate(zip(data.data, data.target))]
        selected = []
        for label in sorted({r["label"] for r in rows}):
            group = [r for r in rows if r["label"] == label and 25 <= len(r["text"].split()) <= 500]
            selected.extend(group[:10 if split == "train" else 4])
        pack[split] = selected
    stream, metadata = io.BytesIO(), io.StringIO(newline="")
    writer = csv.writer(metadata)
    writer.writerow(["path", "label", "title", "split"])
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for split, rows in pack.items():
            for j, row in enumerate(rows):
                path = f"{split}/{row['label']}/{j:04}.txt"
                archive.writestr(path, row["text"])
                writer.writerow([path, row["label"], f"{row['label']} / {split} {j + 1}", split])
        if labeled:
            archive.writestr("metadata.csv", metadata.getvalue())
    return stream.getvalue()
