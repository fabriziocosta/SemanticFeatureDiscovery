"""20 Newsgroups archives using the full official train and test splits."""
import csv
import io
import zipfile


def news20_zip(*, labeled=True):
    """Include every nonempty post after stripping headers, footers and quotes."""
    from sklearn.datasets import fetch_20newsgroups

    stream, metadata = io.BytesIO(), io.StringIO(newline="")
    writer = csv.writer(metadata)
    writer.writerow(["path", "label", "title", "split"])
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for split in ("train", "test"):
            data = fetch_20newsgroups(subset=split, remove=("headers", "footers", "quotes"))
            for i, (text, target) in enumerate(zip(data.data, data.target, strict=True)):
                if not text.strip():
                    continue
                label = data.target_names[target]
                path = f"{split}/{label}/{i:05}.txt"
                archive.writestr(path, text)
                writer.writerow([path, label, f"{label} / {split} {i + 1}", split])
        if labeled:
            archive.writestr("metadata.csv", metadata.getvalue())
    return stream.getvalue()
