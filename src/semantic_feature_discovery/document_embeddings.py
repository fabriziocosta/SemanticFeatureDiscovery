"""Cached document vectors using the embedding role of a model suite."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from .models import OLLAMA_URL, question_client

CHUNK_BYTES = 6000
BATCH_SIZE = 32


def _chunks(text):
    data = text.encode("utf-8")
    if not text.strip():
        raise ValueError("Cannot embed an empty document.")
    start = 0
    while start < len(data):
        # Split on Unicode character boundaries without dropping any bytes.
        end = min(start + CHUNK_BYTES, len(data))
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        yield data[start:end].decode("utf-8"), end-start
        start = end


def embed_documents(texts, provider, model, *, cache_path=None, api_key=None, progress=None):
    """Embed all chunks, then average their vectors by UTF-8 byte count."""
    identity = ["document-embedding-v1", provider, model]
    if provider == "ollama":
        identity.append(os.getenv("OLLAMA_BASE_URL", OLLAMA_URL).rstrip("/"))
    prefix = json.dumps(identity).encode() + b"\0"
    documents, inputs = [], {}
    for text in texts:
        parts = []
        for value, size in _chunks(text):
            key = hashlib.sha256(prefix + value.encode("utf-8")).hexdigest()
            inputs.setdefault(key, value)
            parts.append((key, size))
        documents.append(parts)

    if not documents:
        raise ValueError("No documents to embed.")
    if cache_path is not None:
        file = Path(cache_path)
        if any(Path(str(file)+suffix).is_symlink() for suffix in ("","-wal","-shm","-journal")):
            raise ValueError("Document embedding cache files cannot be links.")
        file.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path if cache_path is not None else ":memory:")) as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        keys = list(inputs)
        vectors = {}
        for start in range(0, len(keys), 256):
            batch = keys[start:start+256]
            sql = f"SELECT key, vector FROM vectors WHERE key IN ({','.join('?' for _ in batch)})"
            vectors.update((k, np.frombuffer(v, dtype="<f4")) for k,v in cache.execute(sql,batch))
        missing = [k for k in keys if k not in vectors]
        if progress:
            progress(len(vectors), len(keys))
        if missing:
            with question_client(provider, api_key=api_key) as client:
                for start in range(0, len(missing), BATCH_SIZE):
                    if progress:
                        progress(len(vectors), len(keys))
                    batch = missing[start:start+BATCH_SIZE]
                    data = client.embeddings.create(model=model, input=[inputs[k] for k in batch]).data
                    ordered = sorted(data, key=lambda entry: entry.index)
                    if [entry.index for entry in ordered] != list(range(len(batch))):
                        raise ValueError("Document embedding response did not match the requested inputs.")
                    records = []
                    for k,entry in zip(batch, ordered):
                        v = np.asarray(entry.embedding, dtype="<f4")
                        if v.ndim != 1 or not np.isfinite(v).all() or not np.any(v):
                            raise ValueError("The document embedder returned an invalid vector.")
                        vectors[k] = v
                        records.append((k, v.tobytes()))
                    cache.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?)",records)
                    cache.commit()
            if progress:
                progress(len(keys), len(keys))

    if len({len(v) for v in vectors.values()}) != 1:
        raise ValueError("Document embedding widths disagree; use a consistent embedding model and cache.")
    return np.asarray([np.average(np.stack([vectors[k] for k,_ in parts]), axis=0,
                                   weights=[size for _,size in parts])
                       for parts in documents], dtype=np.float32)
