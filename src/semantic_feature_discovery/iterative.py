"""Iterate unsupervised question discovery using cloneable sklearn components."""
from dataclasses import asdict, dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import clone

from .clustering import ClusterDiscovery
from .discovery import attach_text, plan_comparisons
from .models import OpenAIDecisionsBackend, QUESTION_MODEL, Question, generate_questions
from .ranking import rank_features
from .transformers import MODES, QuestionFeatureTransformer, _texts


@dataclass(frozen=True)
class DiscoveryRound:
    """One fitted geometry and the question bank that actually produced it."""

    step: int
    labels: np.ndarray
    embedding: np.ndarray
    questions: tuple[Question, ...]
    ranking: tuple[tuple[str, float], ...] = ()
    proposed: int = 0
    added: int = 0
    dropped: int = 0
    prompt_indices: tuple[int, ...] = ()
    screening_indices: tuple[int, ...] = ()


class IterativeSemanticFeatureDiscovery(QuestionFeatureTransformer):
    """Unsupervised sklearn transformer with a lexical baseline and n_iter updates.

    Pass configured, cloneable embedder and clusterer prototypes. Each geometry
    fit clones both. y is accepted for Pipeline compatibility but never used.
    The original reference block anchors every iteration; noise doesn't enter
    prompts but all training rows are rescored and can rejoin a later cluster.
    transform uses only the final bank and never fits an embedding or clusterer.
    """

    def __init__(self, *, embedder, clusterer, n_iter=3, question_cap=100,
                 reference_vectorizer=None, reference_components=50, anchor_weight=0.6,
                 feature_mode="applicability_product", question_generator=None,
                 question_model=QUESTION_MODEL, prompt_strategy=None,
                 backend_factory=OpenAIDecisionsBackend, cache_path="runs/decisions.sqlite",
                 question_cache_dir=None, allow_requests=True, workers=6, max_chars=12000,
                 between_limit=5, within_limit=3, within_min_size=20, examples_per_role=2,
                 questions_per_packet=4, screening_per_group=12, min_evidence=0.4,
                 redundancy=0.15, random_state=42):
        super().__init__((), backend_factory=backend_factory, cache_path=cache_path,
                         feature_mode=feature_mode, workers=workers, max_chars=max_chars,
                         allow_requests=allow_requests, question_cap=question_cap)
        self.embedder = embedder
        self.clusterer = clusterer
        self.n_iter = n_iter
        self.reference_vectorizer = reference_vectorizer
        self.reference_components = reference_components
        self.anchor_weight = anchor_weight
        self.question_generator = question_generator
        self.question_model = question_model
        self.prompt_strategy = prompt_strategy
        self.question_cache_dir = question_cache_dir
        self.between_limit = between_limit
        self.within_limit = within_limit
        self.within_min_size = within_min_size
        self.examples_per_role = examples_per_role
        self.questions_per_packet = questions_per_packet
        self.screening_per_group = screening_per_group
        self.min_evidence = min_evidence
        self.redundancy = redundancy
        self.random_state = random_state

    def _bank(self, questions):
        return QuestionFeatureTransformer(
            questions, backend_factory=self.backend_factory, cache_path=self.cache_path,
            feature_mode=self.feature_mode, workers=self.workers, max_chars=self.max_chars,
            allow_requests=self.allow_requests, question_cap=400,
        ).fit(())

    @staticmethod
    def _redact(texts):
        packet = [{"id": i} for i in range(len(texts))]
        return [row["text"] for row in attach_text(packet, [{"text": t} for t in texts])]

    def score_distributions(self, X, *, progress_callback=None):
        return super().score_distributions(self._redact(_texts(X)),
                                           progress_callback=progress_callback)

    def _generate(self, packet, mode):
        if self.question_generator is not None:
            return self.question_generator(packet, mode=mode, limit=self.questions_per_packet)
        saved = None
        if self.question_cache_dir is not None:
            key = hashlib.sha256(json.dumps(
                ["iterative-questions-v1", self.question_model, self.questions_per_packet,
                 self.prompt_strategy, mode, packet], sort_keys=True, ensure_ascii=False,
            ).encode()).hexdigest()
            saved = Path(self.question_cache_dir) / f"{key}.json"
            if saved.is_file():
                return [Question(q["text"], q["decision_rule"], tuple(q["yes_ids"]),
                                 tuple(q["no_ids"])) for q in json.loads(saved.read_text())]
        if not self.allow_requests:
            raise RuntimeError("Question cache miss; enable requests or supply a question generator.")
        with OpenAI(base_url="https://api.openai.com/v1", timeout=120, max_retries=1) as client:
            questions = generate_questions(client, packet, limit=self.questions_per_packet,
                                           model=self.question_model, mode=mode,
                                           strategy=self.prompt_strategy, allow_empty=True)
        if saved is not None:
            saved.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=saved.parent, encoding="utf-8", delete=False) as f:
                json.dump([asdict(q) for q in questions], f, ensure_ascii=False)
            Path(f.name).replace(saved)
        return questions

    def _geometry(self, vectors, *, baseline=False):
        return ClusterDiscovery(
            embedder=self.embedder, clusterer=self.clusterer, random_state=self.random_state,
            reference_components=self.reference_components if baseline else None,
            normalize_reference=baseline,
        ).fit(vectors)

    def _split(self, labels, seed):
        prompt, screen = [], []
        rng = np.random.default_rng(seed)
        for group in np.unique(labels[labels >= 0]):
            ids = rng.permutation(np.flatnonzero(labels == group))
            if len(ids) >= 4:
                n = min(self.screening_per_group, max(2, len(ids) // 3))
                screen.extend(map(int, ids[:n]))
                prompt.extend(map(int, ids[n:]))
        return np.asarray(prompt, dtype=int), np.asarray(screen, dtype=int)

    @staticmethod
    def _contrast(plan, partition, screen, by_id):
        labels = partition.labels_[screen]
        if plan["mode"] == "between_groups":
            a, b = plan["cluster_ids"]
            return np.where(labels == a, 0, np.where(labels == b, 1, -1))
        # Assign held-out rows of the parent to the nearest sampled subgroup
        # prototype. The actual held-out text is never shown to the generator.
        names = [f"subgroup_{k}" for k in plan["subgroup_ids"]]
        ref = partition.reference_
        centers = np.stack([
            ref[[by_id[ex["id"]] for ex in plan["examples"] if ex["label"] == name]].mean(axis=0)
            for name in names
        ])
        distance = np.linalg.norm(ref[screen, None, :] - centers[None, :, :], axis=-1)
        return np.where(labels == plan["cluster_ids"][0], np.argmin(distance, axis=1), -1)

    def _blend(self, anchor, features):
        # Mean-impute for geometry only, then center signed semantic variation.
        finite = np.isfinite(features)
        counts = finite.sum(axis=0)
        means = np.divide(np.where(finite, features, 0).sum(axis=0), counts,
                          out=np.zeros(features.shape[1]), where=counts > 0)
        semantic = np.where(finite, features - means, 0)
        varying = np.ptp(semantic, axis=0) > 1e-8
        semantic = semantic[:, varying]
        if not semantic.shape[1]:
            return None
        # Balance the two blocks by their RMS row norm, not their widths.
        norm = np.sqrt(np.mean(np.sum(semantic**2, axis=1)))
        return np.column_stack((np.sqrt(self.anchor_weight) * anchor,
                                np.sqrt(1 - self.anchor_weight) * semantic / norm))

    def _fit(self, X, *, reference_matrix, progress_callback):
        for attr in ("questions_", "n_features_out_", "history_", "cluster_discovery_",
                     "cluster_labels_", "embedding_", "vectorizer_", "n_iter_", "stop_reason_"):
            self.__dict__.pop(attr, None)
        if (not isinstance(self.n_iter, Integral) or isinstance(self.n_iter, bool) or self.n_iter < 1
                or not isinstance(self.question_cap, Integral) or not 1 <= self.question_cap <= 400
                or not 0 < self.anchor_weight < 1 or self.screening_per_group < 2
                or min(self.between_limit, self.within_limit) < 0 or self.examples_per_role < 1
                or self.within_min_size < 4 or not 1 <= self.questions_per_packet <= 100
                or not 0 <= self.min_evidence <= 1 or self.redundancy < 0
                or self.feature_mode not in MODES):
            raise ValueError("Invalid iteration, geometry, screening or question settings.")
        if self.embedder is None or self.clusterer is None:
            raise ValueError("Pass configured embedder and clusterer objects.")

        texts = self._redact(_texts(X))
        if not texts:
            raise ValueError("Pass at least one document.")
        vectorizer = None
        if reference_matrix is None:
            vectorizer = (clone(self.reference_vectorizer) if self.reference_vectorizer is not None
                          else TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))
            reference_matrix = vectorizer.fit_transform(texts)
        elif reference_matrix.shape[0] != len(texts):
            raise ValueError("reference_matrix must have one row per document in the same order.")

        def notify(step, event, **info):
            if progress_callback is not None:
                progress_callback(step, event, info)

        fitted = self._geometry(reference_matrix, baseline=True)
        anchor = fitted.reference_
        history = [DiscoveryRound(0, fitted.labels_, fitted.embedding_, ())]
        notify(0, "geometry", clusters=len(np.unique(fitted.labels_[fitted.labels_ >= 0])))
        bank, output = (), None
        reason = "completed"
        for step in range(1, self.n_iter + 1):
            seed = self.random_state + step if self.random_state is not None else None
            prompt, screen = self._split(fitted.labels_, seed)
            if not len(prompt):
                reason = "no groups large enough for separate prompts and screening"
                break
            lookup = {f"row-{i}": int(i) for i in prompt}
            plans = plan_comparisons(
                list(lookup), fitted.labels_[prompt], fitted.reference_[prompt],
                between_limit=self.between_limit, within_limit=self.within_limit,
                within_min_size=self.within_min_size, per_role=self.examples_per_role, seed=seed,
            )
            if not plans:
                reason = "no eligible comparison packets"
                break
            candidates = {q.id: q for q in bank}
            contrasts, shown = [], set()
            notify(step, "planning", packets=len(plans), screening=len(screen))
            for plan in plans:
                contrast = self._contrast(plan, fitted, screen, lookup)
                if min((contrast == 0).sum(), (contrast == 1).sum()) < 2:
                    continue
                packet = [{**ex, "text": texts[lookup[ex["id"]]][:self.max_chars]}
                          for ex in plan["examples"]]
                shown.update(lookup[ex["id"]] for ex in packet)
                for q in self._generate(packet, plan["mode"]):
                    candidates.setdefault(q.id, q)
                contrasts.append(contrast)
            if not candidates or not contrasts:
                reason = "no candidates with eligible screening contrasts"
                break

            pool = tuple(candidates.values())
            notify(step, "screening", candidates=len(pool), documents=len(screen))
            screening_texts = [texts[i] for i in screen]
            # Support a pool larger than the API per-request limit.
            scores = np.concatenate([
                self._bank(pool[i:i+400]).score_distributions(screening_texts)
                for i in range(0, len(pool), 400)
            ], axis=1)
            ranked = rank_features(scores, fitted.labels_[screen], contrasts=contrasts,
                                   cap=self.question_cap, min_evidence=self.min_evidence,
                                   redundancy=self.redundancy)
            if not ranked:
                reason = "no questions passed screening"
                break
            kept = tuple(pool[i] for i, _ in ranked)
            notify(step, "scoring", questions=len(kept), documents=len(texts))
            matrix = self._bank(kept).transform(texts)
            blended = self._blend(anchor, matrix)
            if blended is None:
                reason = "no varying semantic features"
                break
            fitted = self._geometry(blended)
            old, new = {q.id for q in bank}, {q.id for q in kept}
            ranking = tuple((pool[i].id, score) for i, score in ranked)
            history.append(DiscoveryRound(
                step, fitted.labels_, fitted.embedding_, kept, ranking, len(set(candidates) - old),
                len(new-old), len(old-new), tuple(sorted(shown)), tuple(map(int, screen)),
            ))
            bank, output = kept, matrix
            notify(step, "geometry", clusters=len(np.unique(fitted.labels_[fitted.labels_ >= 0])),
                   questions=len(kept))

        self.history_, self.stop_reason_, self.n_iter_ = tuple(history), reason, len(history) - 1
        self.vectorizer_, self.cluster_discovery_ = vectorizer, fitted
        self.cluster_labels_, self.embedding_ = fitted.labels_, fitted.embedding_
        if output is None:
            # Preserve diagnostics (including the lexical baseline) on a failed pilot.
            raise ValueError(f"No semantic update could be fitted: {reason}.")
        self.questions_, self.n_features_out_ = bank, output.shape[1]
        return output

    def fit(self, X, y=None, *, reference_matrix=None, progress_callback=None):
        self._fit(X, reference_matrix=reference_matrix, progress_callback=progress_callback)
        return self

    def fit_transform(self, X, y=None, *, reference_matrix=None, progress_callback=None):
        return self._fit(X, reference_matrix=reference_matrix, progress_callback=progress_callback)
