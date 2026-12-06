"""One provider-neutral entry point for the three model roles."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

from .cluster_summary import generate_cluster_title
from .document_embeddings import embed_documents
from .models import (
    PROVIDERS, Question, decision_backend_factory, generate_questions, question_client,
    resolve_question_model,
)
from .question_merging import QuestionMergeSettings, embed_questions, propose_merge


@dataclass(frozen=True)
class ModelChoice:
    """A provider and an optional model override for one role."""

    provider: str = "openai"
    model: str | None = None

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {self.provider!r}; choose one of {PROVIDERS}.")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("Model ID must be a nonempty string or None.")


@dataclass(frozen=True)
class ModelSuite:
    """Compose independent role adapters without opening connections on construction.

    Use generate_questions, score_document and embed_questions for direct calls.
    Batch clients can reuse a question session or a decision backend so existing
    retry, cost-estimation and cache behaviour stays intact.
    """

    question: ModelChoice = ModelChoice()
    decision: ModelChoice = ModelChoice()
    embedding: ModelChoice = ModelChoice()
    decision_base_url: str | None = None

    @classmethod
    def from_config(cls, config):
        """Read the three roles from the study configuration, including old runs."""
        discovery = config.get("discovery", {})
        decision = config.get("decision", {})
        embedding = config.get("embedding", {})
        return cls(
            question=ModelChoice(discovery.get("provider", "openai"), discovery.get("question_model")),
            decision=ModelChoice(decision.get("provider", "openai"), decision.get("model")),
            embedding=ModelChoice(embedding.get("provider", "openai"), embedding.get("model")),
            decision_base_url=decision.get("base_url"),
        )

    @property
    def question_model(self):
        return resolve_question_model(self.question.provider, self.question.model)

    @property
    def decision_model(self):
        return self.decision_backend().model

    @property
    def embedding_model(self):
        return QuestionMergeSettings(self.embedding.provider, self.embedding.model).model_id

    @contextmanager
    def question_session(self, *, api_key=None):
        """Share one connection across multiple discovery packets."""
        with question_client(self.question.provider, api_key=api_key) as client:
            yield partial(generate_questions, client, provider=self.question.provider, model=self.question_model)

    def generate_questions(self, examples, *, limit=12, mode="supervised", strategy=None,
                           allow_empty=False, api_key=None):
        """Return validated single-document questions and supporting example IDs."""
        with self.question_session(api_key=api_key) as generate:
            return generate(examples, limit=limit, mode=mode, strategy=strategy, allow_empty=allow_empty)

    @contextmanager
    def cluster_title_session(self, *, api_key=None):
        """Use the same configured generator for descriptive cluster titles."""
        with question_client(self.question.provider,api_key=api_key) as client:
            yield partial(generate_cluster_title,client,provider=self.question.provider,model=self.question_model)

    def decision_backend(self, *, api_key=None):
        """Build a lazy DecisionBackend. The batch caller owns its lifecycle."""
        factory = decision_backend_factory(self.decision.provider, model=self.decision.model,
                                           base_url=self.decision_base_url)
        return factory(api_key=api_key) if api_key is not None else factory()

    def score_document(self, text, questions, *, api_key=None) -> list[list[float] | None]:
        """Return one [yes, no, insufficient evidence] distribution per question."""
        backend = self.decision_backend(api_key=api_key)
        with ExitStack() as stack:
            if hasattr(backend, "close"):
                stack.callback(backend.close)
            return backend.score_document(text, questions)

    def embed_questions(self, questions, *, cache_dir=None, allow_requests=True, api_key=None):
        """Return a question × embedding-width matrix in the selected model's space."""
        settings = QuestionMergeSettings(self.embedding.provider, self.embedding.model)
        return embed_questions(questions, settings, cache_dir=cache_dir, allow_requests=allow_requests,
                               api_key=api_key)

    def embed_documents(self, texts, *, cache_path=None, api_key=None, progress=None):
        """Embed complete documents using the configured embedding role."""
        return embed_documents(texts, self.embedding.provider, self.embedding_model,
                               cache_path=cache_path, api_key=api_key, progress=progress)

    def polish_question(self, question, *, api_key=None) -> Question | None:
        """Polish a user draft, independently of automatic merge suggestions."""
        return propose_merge([question], provider=self.question.provider, model=self.question_model,
                             api_key=api_key, editing=True)

    def rewrite_questions(self, questions, *, cache_dir=None, allow_requests=True,
                          api_key=None) -> Question | None:
        """Propose an equivalent question or veto the merge."""
        return propose_merge(questions, provider=self.question.provider, model=self.question_model,
                             cache_dir=cache_dir, allow_requests=allow_requests, api_key=api_key)
