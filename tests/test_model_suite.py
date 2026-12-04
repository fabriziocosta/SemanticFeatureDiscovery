import json
from pathlib import Path

import httpx
import numpy as np
from openai import OpenAI
from sklearn.base import clone

from experiments.news20.benchmark_models import read_profiles
from semantic_feature_discovery import ModelChoice, ModelSuite, models
from semantic_feature_discovery.models import Question
from semantic_feature_discovery.transformers import QuestionFeatureTransformer


def test_suite_uses_separate_provider_endpoints_and_preserves_role_shapes(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    q = Question("Is snow central?", "Require a central role for snow.")
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((req.url.host, req.url.path, body["model"], req.headers["authorization"]))
        if req.url.path == "/api/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content":
                json.dumps({"questions": [{"text": q.text, "decision_rule": q.decision_rule,
                                           "yes_ids": ["a"], "no_ids": ["b"]}]})}}]})
        if req.url.path == "/v1/systemone":
            return httpx.Response(200, json={"answers": {
                q.id: {"type": "choice", "probabilities": {"yes": .8, "no": .1, "insufficient_evidence": .1}},
            }})
        assert req.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1., 2., 3.]}]})

    monkeypatch.setattr(models, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    suite = ModelSuite.from_config({
        "discovery": {"provider": "openrouter", "question_model": "question-model"},
        "decision": {"provider": "ollama", "model": "decision-model"},
        "embedding": {"provider": "openai", "model": "embedding-model"},
    })
    assert not seen
    bank = suite.generate_questions([
        {"id": "a", "label": "A", "text": "Snow."}, {"id": "b", "label": "B", "text": "Sun."},
    ])
    assert bank[0].id == q.id
    assert suite.score_document("Snow", bank) == [[.8, .1, .1]]
    np.testing.assert_array_equal(suite.embed_questions(bank), [[1., 2., 3.]])
    assert seen == [
        ("openrouter.ai", "/api/v1/chat/completions", "question-model", "Bearer openrouter-test"),
        ("localhost", "/v1/systemone", "decision-model", "Bearer ollama"),
        ("api.openai.com", "/v1/embeddings", "embedding-model", "Bearer openai-test"),
    ]
    transformer = clone(QuestionFeatureTransformer(bank, model_suite=suite, cache_path=tmp_path / "scores.sqlite"))
    np.testing.assert_allclose(transformer.fit_transform(["Snow"]), [[.9, .8]])
    assert transformer.model_suite == suite
    clone(transformer).set_params(allow_requests=False).fit_transform(["Snow"])
    assert len(seen) == 4


def test_literal_notebook_presets_build_the_same_interface():
    profiles = read_profiles(Path("notebooks/00_configure_experiment.ipynb"))
    assert set(profiles) == {"openai", "openrouter", "ollama"}
    for provider, roles in profiles.items():
        assert set(roles) == {"question", "decision", "embedding"}
        suite = ModelSuite(**{role: ModelChoice(provider, model) for role, model in roles.items()})
        assert (suite.question_model, suite.decision_model, suite.embedding_model) == (
            roles["question"], roles["decision"], roles["embedding"])


def test_notebook_worker_defaults_and_override():
    path = Path("notebooks/00_configure_experiment.ipynb")
    cells = json.loads(path.read_text())["cells"]
    source = "".join(next(c["source"] for c in cells if c["cell_type"] == "code"))
    setup = source.split('CONFIG["decision"]["base_url"]', 1)[0]
    for edited, expected in (
        (setup, 4),
        (setup.replace('MODEL_OVERRIDES = {}',
                       'MODEL_OVERRIDES = {"decision": ("ollama", "kev:9b-nvfp4")}'), 1),
        (setup.replace('DECISION_WORKERS = None', 'DECISION_WORKERS = 2'), 2),
    ):
        context = {}
        exec(compile(edited, str(path), "exec"), context)
        assert context["CONFIG"]["decision"]["workers"] == expected
