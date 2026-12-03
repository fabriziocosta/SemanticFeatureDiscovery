import json
from pathlib import Path

import httpx
import numpy as np
from openai import OpenAI

from experiments.news20 import dataset
from semantic_feature_discovery.models import Question, generate_questions, score_documents
from semantic_feature_discovery.ranking import rank_features


def test_openai_request_contract_provenance_distributions_and_cache(tmp_path):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/v1/responses":
            questions = [
                {"text": "Does it mention hockey?", "decision_rule": "Check the post.",
                 "yes_ids": ["a"], "no_ids": ["b"]},
                {"text": "Does it mention skating?", "decision_rule": "Check the post.",
                 "yes_ids": ["missing"], "no_ids": ["b"]},
            ]
            assert body["model"] == "gpt-6.2-sol" and body["store"] is False
            assert body["text"]["format"]["strict"]
            return httpx.Response(200, json={"id": "resp_test", "object": "response",
                "status": "completed", "output": [{"id": "msg_test", "type": "message",
                    "role": "assistant", "status": "completed", "content": [{
                        "type": "output_text", "text": json.dumps({"questions": questions}),
                        "annotations": [],
                    }]}]})
        assert request.url.path == "/v1/decisions"
        assert body["model"] == "gpt-6-luna"
        assert len(body["questions"]) == 2
        assert [x["value"] for x in body["questions"][0]["choices"]] == [
            "yes", "no", "insufficient_evidence"
        ]
        return httpx.Response(200, json={"answers": [
            {"name": body["questions"][1]["name"], "type": "refusal"},
            {"name": body["questions"][0]["name"], "type": "choice", "probabilities": [
                {"value": "insufficient_evidence", "probability": 0.2},
                {"value": "no", "probability": 0.1},
                {"value": "yes", "probability": 0.7},
            ]},
        ]})

    with OpenAI(api_key="mock-only", base_url="https://example.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        examples = [{"id": "a", "label": "sports", "text": "hockey"},
                    {"id": "b", "label": "other", "text": "not hockey"}]
        questions = generate_questions(client, examples)
        assert len(questions) == 1 and questions[0].yes_ids == ("a",)
        questions.append(Question("Second question?", "Use explicit evidence."))
        cache = tmp_path / "scores.sqlite"
        scores = score_documents(client, ["document", ""], questions, cache_path=cache, workers=1)
        np.testing.assert_allclose(scores[0, 0], [0.7, 0.1, 0.2])
        assert np.isnan(scores[0, 1]).all()
        np.testing.assert_allclose(scores[1], [[0, 0, 1], [0, 0, 1]])
        again = score_documents(client, ["document", ""], questions, cache_path=cache, workers=1)
        np.testing.assert_allclose(again, scores, equal_nan=True)
        assert [path for path, _ in calls] == ["/v1/responses", "/v1/decisions"]


def test_rank_features_keeps_reliable_separation_under_cap():
    yes = np.array([[0.1, 0.1, 0], [0.2, 0.2, 0], [0.9, 0.9, 0], [0.8, 0.8, 0]])
    unknown = np.zeros_like(yes)
    unknown[:, 2] = 1.0
    scores = np.stack([yes, 1 - yes - unknown, unknown], axis=-1)
    rank = rank_features(scores, ["a", "a", "b", "b"], cap=1)
    assert len(rank) == 1 and rank[0][0] == 0


def test_dataset_cache_hit_does_not_fetch_and_train_vocab_excludes_test(monkeypatch, tmp_path):
    from types import SimpleNamespace

    calls = []
    def fetch(*, subset, **kwargs):
        calls.append(subset)
        words = ["common alpha", "common beta"] if subset == "train" else ["unseen only"]
        return SimpleNamespace(data=words, target=[0] * len(words), target_names=["topic"])

    monkeypatch.setattr(dataset, "fetch_20newsgroups", fetch)
    cache, hit = dataset.prepare_news20(tmp_path)
    assert cache == Path(tmp_path) / dataset.CACHE_NAME and not hit
    assert dataset.load_vectors(cache, "train").shape == (2, 1)
    assert dataset.load_vectors(cache, "test").nnz == 0
    assert dataset.load_documents(cache, "test")[0]["id"] == "test-00000"
    assert dataset.prepare_news20(tmp_path) == (cache, True)
    assert calls == ["train", "test"]


def test_sampling_keeps_stable_distinct_ids_and_strips_contact_markers():
    from semantic_feature_discovery.discovery import attach_text, sample_group

    x = np.arange(10, dtype=float).reshape(-1, 1)
    ids = np.array([f"doc-{i}" for i in range(len(x))])
    packet = sample_group(x, ids, "cluster_1", np.array([2]), np.array([8]))
    assert len(packet) == len({entry["id"] for entry in packet}) == 6
    assert {e["role"] for e in packet} == {"typical", "boundary", "diverse"}
    docs = {entry["id"]: {"text": "Contact name@example.org https://example.org/test"}
            for entry in packet}
    assert all(p["text"] == "Contact [redacted] [redacted]" for p in attach_text(packet, docs))
