from pathlib import Path


def test_aesop_demo_loads_all_fables_as_unlabeled_documents(monkeypatch):
    app = Path(__file__).resolve().parents[1] / "apps" / "interactive-discovery"
    monkeypatch.syspath_prepend(str(app))
    from datasets.aesop.source import aesop_zip
    from corpus import read_zip

    archive = aesop_zip()
    assert archive == aesop_zip()
    docs, warnings = read_zip(archive)
    assert not warnings
    assert len(docs) == 313
    assert docs[0]["id"] == "001-the-lion-and-the-mouse.txt"
    assert docs[25]["id"] == "026-the-pomegranate-apple-tree-and-bramble.txt"
    assert docs[-1]["id"] == "313-the-brazier-and-his-dog.txt"
    assert "Mouse running over his face" in docs[0]["text"]
    assert all(doc["label"] is None and doc["split"] is None for doc in docs)
    assert all("PROJECT GUTENBERG" not in doc["text"] for doc in docs)
