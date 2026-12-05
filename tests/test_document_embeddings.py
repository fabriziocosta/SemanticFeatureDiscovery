from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from semantic_feature_discovery import ModelChoice, ModelSuite
from semantic_feature_discovery import document_embeddings as backend


def test_complete_unicode_documents_use_versioned_deduplicated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "CHUNK_BYTES", 6)
    path = tmp_path/"documents.sqlite"
    text = "abc🧪abc🧪"
    parts = list(backend._chunks(text))
    assert "".join(chunk for chunk, _ in parts) == text
    assert sum(n for _, n in parts) == len(text.encode())
    assert all(size <= 6 for _, size in parts)
    calls = []

    @contextmanager
    def client(provider, api_key=None):
        def create(*, model, input):
            calls.append((provider, model, input))
            return SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=[len(chunk.encode()), 1.])
                for i, chunk in reversed(list(enumerate(input)))
            ])
        yield SimpleNamespace(embeddings=SimpleNamespace(create=create))

    monkeypatch.setattr(backend, "question_client", client)
    suite = ModelSuite(embedding=ModelChoice("ollama", "first"))
    vectors = suite.embed_documents([text, "Other", text], cache_path=path)
    assert len(calls)==1 and len(calls[0][2])==4  # Three distinct chunks and one other document.
    np.testing.assert_allclose(vectors[[0,2]], [[5, 1], [5, 1]])
    np.testing.assert_array_equal(suite.embed_documents(["Other", text],cache_path=path),vectors[[1,0]])
    assert len(calls)==1
    ModelSuite(embedding=ModelChoice("ollama","second")).embed_documents([text],cache_path=path)
    assert len(calls)==2
