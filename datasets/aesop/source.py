"""Offline, unlabeled Aesop's Fables demo from Project Gutenberg eBook #21."""
import io
import json
from pathlib import Path
import re
import unicodedata
import zipfile

_CORPUS = Path(__file__).resolve().parent / "data" / "aesop-fables.jsonl"


def aesop_zip() -> bytes:
    """Return one flat UTF-8 text member per fable, in the original book order."""
    buffer = io.BytesIO()
    with _CORPUS.open(encoding="utf-8") as source, zipfile.ZipFile(buffer, "w") as archive:
        for line in source:
            row = json.loads(line)
            title = row["title"]
            ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
            slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
            # The number disambiguates repeated titles and preserves source order.
            entry = zipfile.ZipInfo(f"{row['number']:03d}-{slug}.txt")
            archive.writestr(
                entry, f"{title}\n\n{row['body']}\n", compress_type=zipfile.ZIP_DEFLATED,
            )
    return buffer.getvalue()
