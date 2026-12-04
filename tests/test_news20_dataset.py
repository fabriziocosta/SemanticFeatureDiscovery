from collections import Counter
import csv
from io import BytesIO, StringIO
from types import SimpleNamespace
from zipfile import ZipFile

from datasets.news20.source import news20_zip


def test_news20_archive_keeps_full_splits_and_omits_empty_posts(monkeypatch):
    def fetch(*, subset, remove):
        assert remove == ("headers", "footers", "quotes")
        n = 24 if subset == "train" else 16
        return SimpleNamespace(data=["text"] * n + [" "], target=[0] * (n + 1), target_names=["topic"])

    monkeypatch.setattr("sklearn.datasets.fetch_20newsgroups", fetch)
    with ZipFile(BytesIO(news20_zip())) as z:
        rows = list(csv.DictReader(StringIO(z.read("metadata.csv").decode())))
        assert Counter(row["split"] for row in rows) == {"train": 24, "test": 16}
        assert {row["path"] for row in rows} == set(z.namelist()) - {"metadata.csv"}
    with ZipFile(BytesIO(news20_zip(labeled=False))) as z:
        assert len(z.namelist()) == 40
        assert "metadata.csv" not in z.namelist()
