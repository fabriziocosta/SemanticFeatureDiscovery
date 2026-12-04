import json
from collections import Counter
from threading import Lock
import time

import httpx
import numpy as np
from openai import AuthenticationError, OpenAI, RateLimitError
import pytest
import yaml

from experiments.news20.config import load_experiment
from semantic_feature_discovery import models

Q = models.Question("Does it mention snow?", "Look for textual evidence.")
EXAMPLES = [{"id": "a", "label": "winter", "text": "snow"},
            {"id": "b", "label": "summer", "text": "sun"}]


def test_openrouter_chat_generation_and_jev_round_trip(monkeypatch, tmp_path):
    calls = []
    second = models.Question("Does it mention rain?", "Look for textual evidence.")

    def handler(request):
        assert request.headers["authorization"] == "Bearer openrouter-mock"
        assert request.url.host == "openrouter.ai"
        path = request.url.path
        calls.append(path)
        body = json.loads(request.content)
        if path == "/api/v1/chat/completions":
            assert body["model"] == models.OPENROUTER_QUESTION_MODEL
            assert body["provider"] == {"require_parameters": True}
            assert body["response_format"]["json_schema"]["strict"]
            assert json.loads(body["messages"][1]["content"])[0]["id"] == "a"
            content = {"questions": [
                {"text": Q.text, "decision_rule": Q.decision_rule, "yes_ids": ["a"], "no_ids": ["b"]},
                {"text": second.text, "decision_rule": second.decision_rule, "yes_ids": ["fake"], "no_ids": ["b"]},
            ]}
            return httpx.Response(200, json={"choices": [
                {"message": {"role": "assistant", "content": json.dumps(content)}, "finish_reason": "stop"}
            ]})
        assert path == "/api/alpha/decisions"
        assert body["model"] == models.JEV_MODEL
        assert body["state"] == "A snowy day"
        assert set(body["questions"]) == {Q.id, second.id}
        assert set(body["questions"][Q.id]["criteria"]) == set(models.OUTCOMES)
        return httpx.Response(200, json={"answers": {
            second.id: {"type": "refusal"},
            Q.id: {"type": "choice", "probabilities": {"no": .1, "insufficient_evidence": .2, "yes": .7}},
        }})

    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-mock")
    monkeypatch.setattr(models, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    with models.question_client("openrouter") as client:
        bank = models.generate_questions(client, EXAMPLES, provider="openrouter")
    assert [q.id for q in bank] == [Q.id]
    bank.append(second)
    backend = models.decision_backend_factory("openrouter")()
    cache = tmp_path / "scores.sqlite"
    try:
        scores = models.score_with_backend(backend, ["A snowy day", "A snowy day"], bank, cache_path=cache)
    finally:
        backend.close()
    np.testing.assert_allclose(scores[:, 0], [[.7, .1, .2], [.7, .1, .2]])
    assert np.isnan(scores[:, 1]).all()
    assert calls == ["/api/v1/chat/completions", "/api/alpha/decisions"]
    monkeypatch.delenv("OPENROUTER_API_KEY")
    np.testing.assert_equal(models.score_with_backend(
        backend, ["A snowy day", "A snowy day"], bank, cache_path=cache, allow_requests=False), scores)
    with pytest.raises(RuntimeError, match="Cache misses"):
        models.score_with_backend(models.OpenAIDecisionsBackend(), ["A snowy day"],
                                  bank, cache_path=cache, allow_requests=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        models.question_client("openrouter")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        backend.score_document("a different document", bank)
    assert backend.estimate_cost(["ice", "ice"], bank)["requests"] == 1
    with pytest.raises(ValueError, match="decision.base_url"):
        models.decision_backend_factory("openrouter", base_url=models.OPENAI_URL)


def test_jev_invalid_distribution_is_not_silently_cached(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"answers": {
            Q.id: {"type": "choice", "probabilities": {"yes": .7, "no": .1, "insufficient_evidence": .5}}
        }})

    with OpenAI(api_key="mock", base_url=models.OPENROUTER_DECISIONS_URL,
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        backend = models.OpenRouterDecisionsBackend(client)
        cache = tmp_path / "scores.sqlite"
        with pytest.raises(RuntimeError, match="Invalid Decisions probability"):
            models.score_with_backend(backend, ["snow"], [Q], cache_path=cache)
        with pytest.raises(RuntimeError, match="Cache misses"):
            models.score_with_backend(backend, ["snow"], [Q], cache_path=cache, allow_requests=False)


def _api_error(cls, status, headers=None, body=None):
    request = httpx.Request("POST", models.OPENROUTER_DECISIONS_URL + "/decisions")
    response = httpx.Response(status, request=request, headers=headers)
    return cls("mock failure", response=response, body=body)


def test_adaptive_workers_retry_and_keep_order_cache_and_progress(monkeypatch, tmp_path, caplog):
    attempts = Counter()
    lock = Lock()
    active = peak = 0

    class Backend:
        cache_identity = ("adaptive-test",)

        def score_document(self, text, questions):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(active, peak)
                attempts[text] += 1
                n = attempts[text]
            try:
                time.sleep(.006)  # Make the configured concurrency observable.
                if n == 1 and text == "0":
                    raise _api_error(RateLimitError, 429, {"retry-after": "0.020"})
                return [[int(text) / 20, 0, 1 - int(text) / 20]]
            finally:
                with lock:
                    active -= 1

    docs = [str(i) for i in range(20)] + ["0"]
    progress = []
    scores = models.score_with_backend(
        Backend(), docs, [Q], cache_path=tmp_path / "scores.sqlite", workers=4,
        progress_callback=lambda complete, total: progress.append((complete, total)),
    )
    np.testing.assert_allclose(scores[:, 0, 0], [int(text) / 20 for text in docs])
    assert peak == 4
    assert "reducing concurrency to 2/4 workers" in caplog.text
    assert attempts["0"] == 2 and all(attempts[str(i)] == 1 for i in range(1, 20))
    assert progress[-1] == (21, 21)
    assert models._retry_delay(_api_error(RateLimitError, 429, {"retry-after": "2"}), 0) == 2


@pytest.mark.parametrize("error,adaptive,tries", [
    (_api_error(AuthenticationError, 401), True, 1),
    (_api_error(RateLimitError, 429, body={"code": "insufficient_quota"}), True, 1),
    (_api_error(RateLimitError, 429), False, 1),
    (_api_error(RateLimitError, 429), True, 4),
])
def test_retry_limits_and_permanent_failure(monkeypatch, tmp_path, error, adaptive, tries):
    calls = []

    class Backend:
        cache_identity = ("failure-test",)
        def score_document(self, text, questions):
            calls.append(text)
            raise error

    monkeypatch.setattr(models, "_retry_delay", lambda *_: 0)
    with pytest.raises(type(error)):
        models.score_with_backend(Backend(), ["bad"], [Q], cache_path=tmp_path / "retry.sqlite",
                                  workers=200, adaptive_workers=adaptive)
    assert calls == ["bad"] * tries


def test_provider_and_worker_settings_do_not_mix_model_cache_paths(tmp_path):
    config = {"seed": 42, "num_instances_per_class": 20,
              "paths": {"runs": "runs", "dataset_cache": "cache"}, "prepare": {"remove": []},
              "clustering": {"min_cluster_size": 12}, "discovery": {"question_model": models.QUESTION_MODEL},
              "decision": {"model": models.DECISION_MODEL, "workers": 6}}
    path = tmp_path / "test.yaml"

    def load():
        path.write_text(yaml.safe_dump(config))
        return load_experiment(tmp_path, path)

    old = load()
    config["discovery"]["provider"] = "openai"
    config["decision"].update(provider="openai", workers=300, adaptive_workers=False)
    assert load().root == old.root
    config["decision"].update(provider="openrouter", model=models.JEV_MODEL)
    new = load()
    assert new.root != old.root and new.dataset == old.dataset


def test_ollama_systemone_native_scores_and_cache(monkeypatch, tmp_path):
    second = models.Question("Does it mention rain?", "Use the text.")
    calls = []

    def handler(request):
        assert request.url.host == "localhost"
        assert request.url.path == "/v1/systemone"
        body = json.loads(request.content)
        assert body["model"] == models.OLLAMA_DECISION_MODEL
        assert body["state"] == "A snowy day"
        assert list(body["questions"]) == [Q.id, second.id]
        assert set(body["questions"][Q.id]["criteria"]) == set(models.OUTCOMES)
        calls.append(request.url.path)
        return httpx.Response(200, json={"answers": {
            second.id: {"type": "choice", "probabilities": {"no": .7, "insufficient_evidence": .2, "yes": .1}},
            Q.id: {"type": "choice", "probabilities": {"no": .1, "insufficient_evidence": .2, "yes": .7}},
        }})

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr(models, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    backend = models.decision_backend_factory("ollama")()
    assert backend.cache_identity[0] == "ollama-systemone"
    bank = [Q, second]
    cache = tmp_path / "scores.sqlite"
    try:
        scores = models.score_with_backend(backend, ["A snowy day"], bank, cache_path=cache)
        cached = models.score_with_backend(backend, ["A snowy day"], bank,
                                           cache_path=cache, allow_requests=False)
    finally:
        backend.close()
    np.testing.assert_allclose(scores, [[[.7, .1, .2], [.1, .7, .2]]])
    np.testing.assert_array_equal(scores, cached)
    assert calls == ["/v1/systemone"]


def test_question_scoring_requires_main_topic_evidence():
    payload = models._question_payload(Q)
    assert "main topic" in payload["instructions"]
    assert "passing mention" in payload["instructions"]
    assert "insufficient evidence, not yes or no" in payload["instructions"]
    assert "main-topic" in models.POLICY_VERSION
