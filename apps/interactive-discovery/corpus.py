"""Local dataset ingestion and deterministic corpus snapshots."""
import csv
import gzip
import io
import os
from pathlib import PurePosixPath
import re
import stat
import tarfile
import zipfile

import numpy as np

MAX_UPLOAD = 25 * 1024**2
MAX_EXPANDED = 120 * 1024**2
MAX_MEMBER = 2 * 1024**2
MAX_MEMBERS = 25_000


def safe_path(name):
    parts = name.split("/")
    if (not name or "\\" in name or any(part in ("", ".", "..") for part in parts)
            or re.match(r"^[A-Za-z]:", name) or any(ord(c) < 32 for c in name)):
        raise ValueError("The archive contains an unsafe relative path.")
    return "/".join(parts)


def read_zip(raw):
    if len(raw) > MAX_UPLOAD:
        raise ValueError("ZIP exceeds the 25 MB upload limit.")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_MEMBERS or sum(i.file_size for i in entries) > MAX_EXPANDED:
                raise ValueError("Archive exceeds the entry count or expanded size limit.")
            seen = set()
            files = []
            for entry in entries:
                name = safe_path(entry.filename.rstrip("/") if entry.is_dir() else entry.filename)
                if name in seen or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                    raise ValueError("Archive contains duplicate paths, links, or encrypted items.")
                seen.add(name)
                if not entry.is_dir() and not name.startswith("__MACOSX/"):
                    files.append((name, entry.file_size, entry))
            return _read_documents(files, archive.open)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError("Could not read this ZIP archive.") from exc


def read_tgz(raw):
    """Read a bounded gzip tar dataset in memory; never extract its paths."""
    if len(raw) > MAX_UPLOAD:
        raise ValueError("TGZ exceeds the 25 MB upload limit.")
    # Allow room for TAR headers, alignment padding and the end marker.
    limit = MAX_EXPANDED + MAX_MEMBERS * 1024 + 10240
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            expanded = stream.read(limit + 1)
        if len(expanded) > limit:
            raise ValueError("Archive exceeds the expanded size limit.")
        with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
            files, seen, total = [], set(), 0
            for index, entry in enumerate(archive):
                total += entry.size
                if index >= MAX_MEMBERS or total > MAX_EXPANDED or entry.size < 0:
                    raise ValueError("Archive exceeds the entry count or expanded size limit.")
                name = entry.name
                while name.startswith("./"):
                    name = name[2:]
                if entry.isdir() and name in {"", "."}:
                    continue
                name = safe_path(name.rstrip("/") if entry.isdir() else name)
                if (name in seen or getattr(entry, "sparse", None) is not None or
                        not (entry.isdir() or entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE))):
                    raise ValueError("Archive contains duplicate paths, links, or special items.")
                seen.add(name)
                if not entry.isdir() and not name.startswith("__MACOSX/"):
                    files.append((name, entry.size, entry))
            return _read_documents(files, archive.extractfile)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError("Could not read this TGZ archive.") from exc


def read_directory(root):
    files = []
    for directory, subdirs, names in os.walk(root, followlinks=False, onerror=_walk_error):
        parent = root.joinpath(directory)
        subdirs[:] = sorted(n for n in subdirs if not n.startswith(".") and not (parent/n).is_symlink())
        for name in sorted(names):
            item = parent/name
            if name.startswith(".") or item.is_symlink() or not item.is_file():
                continue
            rel = item.relative_to(root).as_posix()
            if rel != "metadata.csv" and item.suffix.lower() not in {".txt", ".md"}:
                continue
            files.append((safe_path(rel), item.stat().st_size, item))
            if len(files) > MAX_MEMBERS:
                raise ValueError("Folder exceeds the document count limit.")
    if sum(size for _, size, _ in files) > MAX_EXPANDED:
        raise ValueError("Folder exceeds the 120 MB dataset size limit.")
    return _read_documents(files, lambda path: _open_regular(root, path))


def _walk_error(error):
    raise error


def _open_regular(root, path):
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Dataset links are not followed.")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("Expected a regular document file.")
    return os.fdopen(fd, "rb")


def _read_documents(files, open_file):
    docs, metadata, warnings = [], {}, []
    for name, size, pointer in files:
        is_csv = name == "metadata.csv"
        if not is_csv and PurePosixPath(name).suffix.lower() not in {".txt", ".md"}:
            warnings.append(f"Skipped unsupported file: {name}")
            continue
        if size > MAX_MEMBER:
            warnings.append(f"Skipped oversized file: {name}")
            continue
        try:
            with open_file(pointer) as stream:
                data = stream.read(MAX_MEMBER + 1)
            if len(data) > MAX_MEMBER:
                raise ValueError("Document exceeds its size limit.")
            text = data.decode("utf-8-sig")
        except UnicodeError:
            warnings.append(f"Skipped non-UTF-8 file: {name}")
            continue
        if is_csv:
            reader = csv.DictReader(io.StringIO(text, newline=""))
            if not {"path", "label"} <= set(reader.fieldnames or []):
                raise ValueError("metadata.csv must have path and label columns.")
            for row in reader:
                path = safe_path((row.get("path") or "").strip())
                if path in metadata:
                    warnings.append(f"Duplicate metadata path ignored: {path}")
                    continue
                fold = (row.get("split") or "").strip().lower()
                if fold not in ("", "train", "test"):
                    warnings.append(f"Ignored invalid split for {path}")
                    fold = ""
                metadata[path] = ((row.get("label") or "").strip() or None,
                                  (row.get("title") or "").strip() or None, fold or None)
        elif text.strip():
            docs.append(dict(id=name, title=PurePosixPath(name).name, text=text,
                             words=len(text.split()), label=None, split=None))
        else:
            warnings.append(f"Skipped empty file: {name}")
    if not docs:
        raise ValueError("No nonempty UTF-8 text documents were found.")
    lookup = {d["id"]: d for d in docs}
    for path, (label, title, fold) in metadata.items():
        if path not in lookup:
            warnings.append(f"No supported document matches metadata path: {path}")
        else:
            lookup[path].update(label=label, title=title or lookup[path]["title"], split=fold)
    return sorted(docs, key=lambda d: d["id"]), warnings


def with_labels(docs, folders=False):
    # Use category, not the train/test container, for conventional News20 ZIPs.
    if not folders:
        return docs
    def folder_label(path):
        parts = path.split("/")
        return parts[-2] if len(parts) > 1 else None
    return [dict(d, label=folder_label(d["id"])) for d in docs]


def split_indices(docs, seed):
    labels = {d["label"] for d in docs if d["label"] is not None}
    train, test = [], []
    rng = np.random.default_rng(seed)
    for label in sorted(labels):
        ids = [i for i, d in enumerate(docs) if d["label"] == label]
        explicit_train = [i for i in ids if docs[i].get("split") == "train"]
        explicit_test = [i for i in ids if docs[i].get("split") == "test"]
        if explicit_train and explicit_test:
            test.extend(explicit_test)
            train.extend(i for i in ids if i not in explicit_test)
        elif len(ids) >= 5:
            r = rng.permutation(ids)
            n = min(len(ids)-4, max(1, round(.2*len(ids))))
            test.extend(map(int,r[:n]))
            train.extend(map(int,r[n:]))
        else:
            train.extend(ids)
    return sorted(train), sorted(test)


def preview(docs, filters):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = with_labels(docs, filters["folder_labels"])
    train, test = split_indices(docs, filters["seed"])
    by_id = {d["id"]: i for i, d in enumerate(docs)}
    by_label, excluded = {}, {}
    for d in docs:
        if d["words"] < filters["min_words"] or (filters["max_words"] and d["words"] > filters["max_words"]):
            excluded[d["id"]] = "length"
        else:
            by_label.setdefault(d["label"], []).append(d["id"])
    labels = sorted(k for k in by_label if k is not None)
    if filters["max_classes"]:
        for label in labels[filters["max_classes"]:]:
            excluded.update((i, "class limit") for i in by_label[label])
    rng = np.random.default_rng(filters["seed"])
    train_set, test_set = set(train), set(test)
    if filters["per_class"]:
        for label in labels:
            ids = [i for i in by_label[label] if i not in excluded]
            ids = list(rng.permutation(ids))
            # Round-robin across imported splits to retain held-out coverage
            # in the capped sample when there is room for both.
            if filters["mode"] == "supervised":
                a = [i for i in ids if by_id[i] in train_set]
                b = [i for i in ids if by_id[i] in test_set]
                if a and b and filters["per_class"] >= 2:
                    ids = [a[0], b[0]] + [i for i in ids if i not in {a[0], b[0]}]
            excluded.update((str(i), "per-class limit") for i in ids[filters["per_class"]:])
    if filters["max_documents"]:
        buckets = [list(rng.permutation([i for i in by_label[k] if i not in excluded]))
                   for k in labels + ([None] if None in by_label else [])]
        ordering = [str(bucket[i]) for i in range(max(map(len, buckets), default=0))
                    for bucket in buckets if i < len(bucket)]
        excluded.update((i, "total limit") for i in ordering[filters["max_documents"]:])
    included = [i for i,d in enumerate(docs) if d["id"] not in excluded]
    unusual, notice = {}, None
    if filters["outlier_percent"] and len(included) >= 4:
        fit = [i for i in included if filters["mode"] != "supervised" or i in train_set]
        if len(fit) >= 3:
            try:
                vec = TfidfVectorizer(max_features=20_000, sublinear_tf=True).fit([docs[i]["text"] for i in fit])
                x = vec.transform([docs[i]["text"] for i in included])
                ix = [j for j,i in enumerate(included) if i in set(fit)]
                n = min(12, x.shape[1]-1, len(ix)-1)
                if n < 1:
                    raise ValueError("Not enough distinct words.")
                z = TruncatedSVD(n_components=n, random_state=filters["seed"]).fit(x[ix]).transform(x)
                dist = np.linalg.norm(z - np.median(z[ix], axis=0), axis=1)
                threshold = np.percentile(dist[ix], 100-filters["outlier_percent"])
                unusual = {docs[i]["id"]: float(d) for i,d in zip(included,dist) if d > threshold}
                if filters["outliers_on"]:
                    excluded.update((i, "unusual document") for i in unusual)
                    included = [i for i in included if docs[i]["id"] not in excluded]
            except ValueError:
                notice = "Not enough usable text to estimate unusual-document distances."
        else:
            notice = "Not enough training documents for an outlier preview."
    keep = set(included)
    counts = [{"label": k, "original": sum(d["label"]==k for d in docs),
               "included": sum(docs[i]["label"]==k for i in included)}
              for k in sorted({d["label"] for d in docs if d["label"] is not None})]
    return docs, included, {
        "total": len(docs), "included": len(included), "classes": counts,
        "exclude_counts": {k:sum(x==k for x in excluded.values()) for k in sorted(set(excluded.values()))},
        "examples": [{"id": i, "reason": v, "words": docs[by_id[i]]["words"]} for i,v in list(excluded.items())[:20]],
        "unusual": [{"id":i, "distance":v} for i,v in sorted(unusual.items(),key=lambda x:-x[1])[:20]],
        "unusual_count": len(unusual), "notice": notice,
        "lengths": [d["words"] for d in docs],
        "train": sorted(train_set & keep), "test": sorted(test_set & keep),
        "test_original": len(test),
    }
