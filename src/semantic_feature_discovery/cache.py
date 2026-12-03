"""Generic readers for document and sparse-vector cache files."""

import json
from pathlib import Path

import scipy.sparse as sp


def _split_path(cache: Path, split: str, suffix: str) -> Path:
    """Resolve a cache split name without allowing paths outside the cache."""
    if not split or Path(split).name != split or split in {".", ".."}:
        raise ValueError(f"Invalid split name: {split!r}")
    return Path(cache) / f"{split}.{suffix}"


def load_documents(cache: Path, split: str) -> list[dict]:
    """Load JSONL document records from a named cache split."""
    with _split_path(cache, split, "jsonl").open(encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def load_vectors(cache: Path, split: str) -> sp.csr_matrix:
    """Load a named sparse-vector cache split as CSR."""
    return sp.load_npz(_split_path(cache, split, "npz")).tocsr()
