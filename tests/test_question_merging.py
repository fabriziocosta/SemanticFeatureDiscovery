import json

import httpx
import numpy as np
from openai import OpenAI
import pytest

from semantic_feature_discovery import models
from semantic_feature_discovery.models import Question
from semantic_feature_discovery.question_merging import (
    QuestionMergeSettings, embed_questions, propose_merge, tight_groups, validate_replacement,
)


def test_complete_linkage_does_not_merge_a_chain():
    theta = np.deg2rad([0, 15, 30])
    vectors = np.column_stack([np.cos(theta), np.sin(theta)])
    groups = tight_groups(vectors, .93)
    assert len(groups) == 1 and len(groups[0]) == 2
    assert set(groups[0]) != {0, 2}


def outcomes(yes, unknown=.05):
    yes = np.asarray(yes)
    unknown = np.broadcast_to(unknown, yes.shape)
    return np.stack((yes, 1 - yes - unknown, unknown), axis=-1)


def test_held_out_probe_rejects_loss_of_disagreement_and_coverage():
    settings = QuestionMergeSettings("ollama")
    labels = np.repeat([0, 1], 6)
    good = outcomes(np.where(labels == 0, .85, .05))[:, None, :]
    contrasts = [("test", labels, labels)]
    duplicates = np.concatenate((good, good), axis=1)
    assert validate_replacement(duplicates, duplicates, good, good, contrasts, settings)["accepted"]
    # The second attribute varies within both classes and cannot be interpolated
    # from the first attribute. Classification accuracy alone misses this loss.
    different = outcomes(np.tile([.05, .85], 6))[:, None, :]
    originals = np.concatenate((good, different), axis=1)
    report = validate_replacement(originals, originals, good, good, contrasts, settings)
    assert not report["accepted"] and report["disagreement_rows"] == 6
    assert report["disagreement_error"] > settings.max_feature_error
    silent = outcomes(np.full(len(labels), .05), unknown=.9)[:, None, :]
    report = validate_replacement(duplicates, duplicates, silent, silent, contrasts, settings)
    assert not report["accepted"] and report["coverage_loss"] == 1
    assert not validate_replacement(duplicates, duplicates, good, good, [], settings)["accepted"]


@pytest.mark.parametrize("provider,host,path", [
    ("openai", "api.openai.com", "/v1/embeddings"),
    ("openrouter", "openrouter.ai", "/api/v1/embeddings"),
    ("ollama", "localhost", "/v1/embeddings"),
])
def test_embed_in_order_and_reuse_cache(monkeypatch, tmp_path, provider, host, path):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-mock")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-mock")
    settings = QuestionMergeSettings(provider)
    bank = [Question("Is there rain?", "Require precipitation."), Question("Is there fog?", "Require fog.")]
    calls = []

    def handler(request):
        assert request.url.host == host and request.url.path == path
        body = json.loads(request.content)
        assert body["model"] == settings.model_id
        assert body["input"][0] == "Question: Is there rain?\nEvidence rule: Require precipitation."
        calls.append(body)
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0., 1.]}, {"index": 0, "embedding": [1., 0.]},
        ]})

    monkeypatch.setattr(models, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    np.testing.assert_array_equal(embed_questions(bank, settings, cache_dir=tmp_path), np.eye(2))
    np.testing.assert_array_equal(embed_questions(bank[::-1], settings, cache_dir=tmp_path,
                                                   allow_requests=False), np.eye(2)[::-1])
    assert len(calls) == 1


def test_rewrite_can_veto_and_cache_without_documents(monkeypatch, tmp_path):
    bank = [Question("Is there rain?", "Count heavy rain.", ("private-row",)),
            Question("Is there fog?", "Count fog.")]
    def handler(req):
        assert req.url.path == "/v1/chat/completions"
        payload = json.loads(req.content)
        assert "private-row" not in json.dumps(payload)
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": json.dumps(
                {"action": "do_not_merge", "text": "", "decision_rule": ""})},
            "finish_reason": "stop",
        }]})
    monkeypatch.setattr(models, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    assert propose_merge(bank, provider="ollama", cache_dir=tmp_path) is None
    assert propose_merge(bank, provider="ollama", cache_dir=tmp_path, allow_requests=False) is None


def test_exact_duplicate_documents_are_not_reused_as_validation():
    from semantic_feature_discovery.question_merging import reserve_validation
    texts = ["duplicate", "duplicate"] + [str(i) for i in range(14)]
    labels = np.repeat([0, 1], 8)
    rows = reserve_validation(labels, 4, 42, texts=texts)
    assert len(rows) == 4
    assert not set(rows) & {0, 1}
