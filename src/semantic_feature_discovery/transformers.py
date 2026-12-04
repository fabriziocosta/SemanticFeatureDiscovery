"""Scikit-learn interfaces for fixed and fitted question vocabularies."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from .clustering import ClusterDiscovery
from .discovery import plan_comparisons
from .features import FEATURE_CHANNELS, feature_matrix
from .models import (
    OpenAIDecisionsBackend, Question, generate_questions, question_client, resolve_question_model, score_with_backend,
)
from .ranking import rank_features
from .progress import progress_bar, progress_iter


@dataclass(frozen=True, repr=False)
class _APIKey:
    value: str

    def __repr__(self):
        return "<redacted API key>"


def _texts(X):
    if isinstance(X, str):
        raise ValueError("Pass a sequence of documents, not a single string.")
    text = list(X)
    if any(not isinstance(x, str) for x in text):
        raise ValueError("Expected a one-dimensional sequence of document strings.")
    return text


class QuestionFeatureTransformer(TransformerMixin, BaseEstimator):
    """Score a fixed question bank. fit neither discovers questions nor makes API calls."""

    def __init__(self, questions, *, backend_factory=OpenAIDecisionsBackend,
                 cache_path="runs/decisions.sqlite",
                 workers=4, max_chars=12000, allow_requests=True, question_cap=100, api_key=None,
                 verbose=False, adaptive_workers=True, model_suite=None):
        self.questions = questions
        self.model_suite = model_suite
        self.backend_factory = backend_factory
        self.cache_path = cache_path
        self.workers = workers
        self.adaptive_workers = adaptive_workers
        self.max_chars = max_chars
        self.allow_requests = allow_requests
        self.question_cap = question_cap
        self.api_key = api_key
        self.verbose = verbose

    @property
    def api_key(self):
        """The parameter uses a redacted representation in sklearn displays."""
        return self._api_key

    @api_key.setter
    def api_key(self, key):
        if isinstance(key, str):
            if not key.strip():
                raise ValueError("api_key must be a nonempty string or None.")
            key = _APIKey(key)
        elif key is not None and not isinstance(key, _APIKey):
            raise ValueError("api_key must be a nonempty string or None.")
        self._api_key = key

    def _api_key_value(self):
        return self.api_key.value if self.api_key is not None else None

    def _make_backend(self):
        if self.model_suite is not None:
            return self.model_suite.decision_backend(api_key=self._api_key_value())
        if self.api_key is None:
            return self.backend_factory()
        return self.backend_factory(api_key=self._api_key_value())

    def _score_with_progress(self, backend, texts, questions, *, desc):
        progress = progress_bar(total=len(texts), desc=desc, unit="doc", enabled=self.verbose)
        callback = (lambda completed, total: progress.update(completed - progress.n)
                    if self.verbose else None)
        try:
            return score_with_backend(
                backend, texts, questions, cache_path=Path(self.cache_path),
                workers=self.workers, max_chars=self.max_chars,
                adaptive_workers=self.adaptive_workers,
                allow_requests=self.allow_requests,
                progress_callback=callback if self.verbose else None,
            )
        finally:
            progress.close()

    def fit(self, X, y=None):
        _texts(X)
        bank = tuple(self.questions)
        if (not 0 < len(bank) <= min(self.question_cap, 400)
                or any(not isinstance(q, Question) for q in bank)
                or len({q.id for q in bank}) != len(bank)):
            raise ValueError("Expected a nonempty bank of unique Questions within the cap.")
        self.questions_ = bank
        self.n_features_out_ = len(bank) * len(FEATURE_CHANNELS)
        return self

    def score_distributions(self, X, *, progress_callback=None):
        """Return raw document × question × outcome probabilities before featurising."""
        check_is_fitted(self, "questions_")
        texts = _texts(X)
        backend = self._make_backend()
        try:
            if progress_callback is not None:
                return score_with_backend(
                    backend, texts, self.questions_, cache_path=Path(self.cache_path),
                    workers=self.workers, max_chars=self.max_chars,
                    adaptive_workers=self.adaptive_workers,
                    allow_requests=self.allow_requests, progress_callback=progress_callback,
                )
            return self._score_with_progress(backend, texts, self.questions_, desc="Scoring documents")
        finally:
            if hasattr(backend, "close"):
                backend.close()

    def transform_scores(self, scores):
        """Convert a cached distribution tensor to applicability and product."""
        check_is_fitted(self, "questions_")
        scores = np.asarray(scores)
        if scores.ndim != 3 or scores.shape[1] != len(self.questions_):
            raise ValueError("Score tensor question axis does not match the fitted bank.")
        return feature_matrix(scores)

    def transform(self, X):
        return self.transform_scores(self.score_distributions(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "questions_")
        return np.asarray([f"{q.id}__{c}" for q in self.questions_
                           for c in FEATURE_CHANNELS], dtype=object)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.one_d_array = True
        tags.input_tags.string = True
        return tags


class SemanticFeatureDiscoveryTransformer(QuestionFeatureTransformer):
    """One discovery round in fit; transform scores only the frozen vocabulary.

    Internal scoring rows are excluded from question prompts. In unsupervised
    mode their pseudo-labels come from the reference geometry fitted on X, so
    this is an internal screen, not independent evaluation of that geometry.
    """

    def __init__(self, *, backend_factory=OpenAIDecisionsBackend, question_generator=None,
                 question_model=None, question_provider="openai", prompt_strategy=None,
                 reference_vectorizer=None, cluster_discovery=None, cache_path="runs/decisions.sqlite",
                 workers=4, max_chars=12000,
                 allow_requests=True, question_cap=100, candidates_per_comparison=6,
                 screening_per_group=12, random_state=42, api_key=None, verbose=False, adaptive_workers=True, model_suite=None):
        super().__init__((), backend_factory=backend_factory, cache_path=cache_path,
                         workers=workers, max_chars=max_chars,
                         allow_requests=allow_requests, question_cap=question_cap, api_key=api_key,
                         verbose=verbose, adaptive_workers=adaptive_workers, model_suite=model_suite)
        self.question_generator = question_generator
        self.question_model = question_model
        self.question_provider = question_provider
        self.prompt_strategy = prompt_strategy
        self.reference_vectorizer = reference_vectorizer
        self.cluster_discovery = cluster_discovery
        self.candidates_per_comparison = candidates_per_comparison
        self.screening_per_group = screening_per_group
        self.random_state = random_state

    def fit(self, X, y=None):
        texts = _texts(X)
        if self.screening_per_group < 2 or not 1 <= self.candidates_per_comparison <= 100:
            raise ValueError("Use at least two screening rows and 1–100 candidates per comparison.")
        if self.question_generator is None and not self.allow_requests:
            raise ValueError("Live question generation is disabled; supply a question_generator.")
        if (self.model_suite is not None and self.api_key is not None
                and self.model_suite.question.provider != self.model_suite.decision.provider):
            raise ValueError("Use provider-specific credentials for mixed question and decision providers.")
        supervised = y is not None
        discovery = None
        vectorizer = None
        if supervised:
            labels = np.asarray(y)
            if labels.ndim != 1 or len(labels) != len(texts):
                raise ValueError("y must contain one label per document.")
            usable = np.array([bool(t.strip()) for t in texts])
        else:
            vectorizer = (clone(self.reference_vectorizer) if self.reference_vectorizer is not None
                          else TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))
            discovery = (clone(self.cluster_discovery) if self.cluster_discovery is not None
                         else ClusterDiscovery(random_state=self.random_state, verbose=self.verbose))
            labels = discovery.fit_predict(vectorizer.fit_transform(texts))
            usable = labels >= 0
        rng = np.random.default_rng(self.random_state)
        prompt, screen = [], []
        for group in np.unique(labels[usable]):
            rows = rng.permutation(np.flatnonzero(usable & (labels == group)))
            if len(rows) < 4:
                continue
            take = min(self.screening_per_group, max(2, len(rows) // 3))
            screen.extend(int(i) for i in rows[:take])
            prompt.extend(int(i) for i in rows[take:])
        if len(set(labels[screen])) < 2:
            raise ValueError("Need at least two groups with four usable documents each.")
        doc_index = {f"row-{i}": i for i in prompt}

        def example(i, label, role="example"):
            return {"id": f"row-{i}", "label": str(label), "role": role,
                    "text": re.sub(r"https?://[^\s<>]+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
                                   "[redacted]", texts[i], flags=re.IGNORECASE)}

        if supervised:
            examples = [example(i, group) for group in np.unique(labels[prompt])
                        for i in [j for j in prompt if labels[j] == group][:3]]
            packets = [("supervised", examples)]
        else:
            plans = plan_comparisons(np.asarray(list(doc_index)), labels[prompt],
                                     discovery.reference_[prompt], seed=self.random_state)
            packets = [(p["mode"], [example(doc_index[x["id"]], x["label"], x["role"])
                                    for x in p["examples"]])
                       for p in plans]

        questions, provenance = {}, {}
        with ExitStack() as stack:
            client, generate = None, None
            if self.question_generator is None and self.model_suite is not None:
                generate = stack.enter_context(self.model_suite.question_session(api_key=self._api_key_value()))
            elif self.question_generator is None:
                client = stack.enter_context(question_client(
                    self.question_provider, api_key=self._api_key_value(),
                ))
            for mode, examples in progress_iter(packets, desc="Question packets", unit="packet",
                                                enabled=self.verbose):
                if generate is not None:
                    asked = generate(examples, limit=self.candidates_per_comparison, mode=mode,
                                     strategy=self.prompt_strategy, allow_empty=True)
                elif client is not None:
                    asked = generate_questions(client, examples, limit=self.candidates_per_comparison,
                                               mode=mode, model=resolve_question_model(self.question_provider, self.question_model),
                                               provider=self.question_provider,
                                               strategy=self.prompt_strategy, allow_empty=True)
                else:
                    asked = self.question_generator(examples, mode=mode,
                                                    limit=self.candidates_per_comparison)
                for q in asked:
                    questions.setdefault(q.id, q)
                    provenance.setdefault(q.id, mode)
        if not questions:
            raise ValueError("Discovery did not produce any questions.")
        bank = tuple(questions.values())
        # Decisions accepts at most 400 questions per request.
        if len(bank) > 400:
            raise ValueError("Use a smaller candidate pool for the screening round.")
        backend = self._make_backend()
        try:
            screening_scores = self._score_with_progress(
                backend, [texts[i] for i in screen], bank, desc="Screening documents",
            )
        finally:
            if hasattr(backend, "close"):
                backend.close()
        ranking = rank_features(screening_scores, labels[screen], cap=self.question_cap)
        if not ranking:
            raise ValueError("No questions met the development evidence and utility thresholds.")
        frozen = QuestionFeatureTransformer(
            tuple(bank[i] for i, _ in ranking), backend_factory=self.backend_factory,
            cache_path=self.cache_path, workers=self.workers, max_chars=self.max_chars,
            adaptive_workers=self.adaptive_workers,
            allow_requests=self.allow_requests, question_cap=self.question_cap,
            api_key=self.api_key, verbose=self.verbose, model_suite=self.model_suite,
        ).fit(texts)
        self.questions_ = frozen.questions_
        self.n_features_out_ = frozen.n_features_out_
        self.ranking_ = [(bank[i].id, score) for i, score in ranking]
        self.question_origin_ = provenance
        self.screening_indices_ = np.asarray(screen)
        self.vectorizer_, self.cluster_discovery_ = vectorizer, discovery
        if discovery is not None:
            self.embedding_ = discovery.embedding_
            self.cluster_labels_ = discovery.labels_
        else:
            self.__dict__.pop("embedding_", None)
            self.__dict__.pop("cluster_labels_", None)
        return self
