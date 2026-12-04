"""Iterate question discovery using cloneable sklearn components."""
from dataclasses import asdict, dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.utils.validation import check_array, check_is_fitted

from .clustering import ClusterDiscovery
from .discovery import attach_text, plan_comparisons
from .models import (
    OpenAIDecisionsBackend, Question, generate_questions, question_client, resolve_question_model,
)
from .progress import progress_iter
from .ranking import rank_features
from .supervision import class_comparisons, rank_supervised_questions, validate_labels
from .transformers import QuestionFeatureTransformer, _texts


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
    class_pairs: tuple[tuple[str, str, float], ...] = ()
    anchor_weight: float | None = None
    geometry_input: np.ndarray | None = None


class IterativeSemanticFeatureDiscovery(QuestionFeatureTransformer):
    """Sklearn transformer with a lexical baseline and n_iter updates.

    Pass configured, cloneable embedder and clusterer prototypes. Each geometry
    fit clones both. Set supervision="supervised" to use y in fit. Otherwise
    y is ignored. Supervised pairs use out-of-fold confusions, and the
    same label-balanced screening rows are kept out of prompts at every step.
    classifier defaults to Random Forest; an alternative must support predict_proba.
    The original reference block anchors every iteration; noise doesn't enter
    prompts but all training rows are rescored and can rejoin a later cluster.
    transform uses only the final bank and never fits an embedding or clusterer.
    """

    def __init__(self, *, embedder, clusterer, n_iter=3, question_cap=100,
                 reference_vectorizer=None, reference_components=50, anchor_weight=0.6,
                 question_generator=None,
                 question_model=None, question_provider="openai", prompt_strategy=None,
                 backend_factory=OpenAIDecisionsBackend, cache_path="runs/decisions.sqlite",
                 question_cache_dir=None, allow_requests=True, workers=6, max_chars=12000,
                 between_limit=5, within_limit=3, within_min_size=20, examples_per_role=2,
                 questions_per_packet=4, screening_per_group=12, min_evidence=0.4,
                 redundancy=0.15, random_state=42, supervision="unsupervised", cv_folds=5, classifier=None,
                 api_key=None, verbose=False, anchor_retries=3, anchor_retry_step=0.12,
                 max_anchor_weight=0.9,
                 min_cluster_count_ratio=0.5, max_cluster_count_ratio=1.5,
                 max_coverage_drop=0.2, max_largest_cluster_share_increase=0.15,
                 max_cluster_size_distribution_drift=0.25, min_transition_ari=0.05, adaptive_workers=True):
        super().__init__((), backend_factory=backend_factory, cache_path=cache_path,
                         workers=workers, max_chars=max_chars,
                         allow_requests=allow_requests, question_cap=question_cap, api_key=api_key,
                         verbose=verbose, adaptive_workers=adaptive_workers)
        self.embedder = embedder
        self.clusterer = clusterer
        self.n_iter = n_iter
        self.reference_vectorizer = reference_vectorizer
        self.reference_components = reference_components
        self.anchor_weight = anchor_weight
        self.question_generator = question_generator
        self.question_model = question_model
        self.question_provider = question_provider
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
        self.supervision = supervision
        self.cv_folds = cv_folds
        self.classifier = classifier
        self.anchor_retries = anchor_retries
        self.anchor_retry_step = anchor_retry_step
        self.max_anchor_weight = max_anchor_weight
        self.min_cluster_count_ratio = min_cluster_count_ratio
        self.max_cluster_count_ratio = max_cluster_count_ratio
        self.max_coverage_drop = max_coverage_drop
        self.max_largest_cluster_share_increase = max_largest_cluster_share_increase
        self.max_cluster_size_distribution_drift = max_cluster_size_distribution_drift
        self.min_transition_ari = min_transition_ari

    def _bank(self, questions):
        return QuestionFeatureTransformer(
            questions, backend_factory=self.backend_factory, cache_path=self.cache_path,
            workers=self.workers, max_chars=self.max_chars,
            allow_requests=self.allow_requests, question_cap=400, api_key=self.api_key,
            adaptive_workers=self.adaptive_workers,
            verbose=self.verbose,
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
        model = resolve_question_model(self.question_provider, self.question_model)
        version = ("iterative-questions-v1" if self.question_provider == "openai"
                   else "iterative-questions-openrouter-chat-v1")
        saved = None
        if self.question_cache_dir is not None:
            key = hashlib.sha256(json.dumps(
                [version, model, self.questions_per_packet,
                 self.prompt_strategy, mode, packet], sort_keys=True, ensure_ascii=False,
            ).encode()).hexdigest()
            saved = Path(self.question_cache_dir) / f"{key}.json"
            if saved.is_file():
                return [Question(q["text"], q["decision_rule"], tuple(q["yes_ids"]),
                                 tuple(q["no_ids"])) for q in json.loads(saved.read_text())]
        if not self.allow_requests:
            raise RuntimeError("Question cache miss; enable requests or supply a question generator.")
        with question_client(self.question_provider, api_key=self._api_key_value()) as client:
            questions = generate_questions(client, packet, limit=self.questions_per_packet,
                                           model=model, mode=mode, provider=self.question_provider,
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
            normalize_reference=baseline, verbose=self.verbose,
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

    def _blend(self, anchor, features, anchor_weight=None):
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
        weight = self.anchor_weight if anchor_weight is None else anchor_weight
        return np.column_stack((np.sqrt(weight) * anchor,
                                np.sqrt(1 - weight) * semantic / norm))

    @staticmethod
    def _stability(previous, candidate):
        """Compare HDBSCAN partitions without using target labels."""
        old_labels, new_labels = previous.labels_, candidate.labels_
        old_assigned, new_assigned = old_labels >= 0, new_labels >= 0
        old_sizes = np.sort(np.bincount(old_labels[old_assigned]))[::-1] / len(old_labels)
        new_sizes = np.sort(np.bincount(new_labels[new_assigned]))[::-1] / len(new_labels)
        width = max(len(old_sizes), len(new_sizes))
        old_dist = np.pad(old_sizes, (0, width - len(old_sizes)))
        new_dist = np.pad(new_sizes, (0, width - len(new_sizes)))
        return {
            "clusters": int(len(old_sizes)),
            "candidate_clusters": int(len(new_sizes)),
            "coverage": float(old_assigned.mean()),
            "candidate_coverage": float(new_assigned.mean()),
            "largest_share": float(old_sizes[0]) if len(old_sizes) else 0.0,
            "candidate_largest_share": float(new_sizes[0]) if len(new_sizes) else 0.0,
            "size_distribution_drift": float(0.5 * np.abs(old_dist - new_dist).sum()),
            # Treat noise as one group so loss/recovery of coverage affects ARI.
            "transition_ari": float(adjusted_rand_score(old_labels, new_labels)),
        }

    def _stability_reasons(self, stats):
        old_count, new_count = stats["clusters"], stats["candidate_clusters"]
        ratio = new_count / old_count if old_count else (float("inf") if new_count else 1.0)
        reasons = []
        if not self.min_cluster_count_ratio <= ratio <= self.max_cluster_count_ratio:
            reasons.append("cluster_count")
        if stats["coverage"] - stats["candidate_coverage"] > self.max_coverage_drop:
            reasons.append("coverage")
        if (stats["candidate_largest_share"] - stats["largest_share"]
                > self.max_largest_cluster_share_increase):
            reasons.append("largest_cluster_share")
        if stats["size_distribution_drift"] > self.max_cluster_size_distribution_drift:
            reasons.append("cluster_size_distribution")
        if stats["transition_ari"] < self.min_transition_ari:
            reasons.append("transition_ari")
        return reasons

    def _fit(self, X, y, *, reference_matrix, progress_callback):
        for attr in ("questions_", "n_features_out_", "history_", "cluster_discovery_",
                     "cluster_labels_", "embedding_", "vectorizer_", "n_iter_", "stop_reason_", "classes_",
                     "stability_history_"):
            self.__dict__.pop(attr, None)
        if (not isinstance(self.n_iter, Integral) or isinstance(self.n_iter, bool) or self.n_iter < 1
                or not isinstance(self.question_cap, Integral) or not 1 <= self.question_cap <= 400
                or not 0 < self.anchor_weight < 1 or self.screening_per_group < 2
                or min(self.between_limit, self.within_limit) < 0 or self.examples_per_role < 1
                or self.within_min_size < 4 or not 1 <= self.questions_per_packet <= 100
                or not 0 <= self.min_evidence <= 1 or self.redundancy < 0):
            raise ValueError("Invalid iteration, geometry, screening or question settings.")
        if (not isinstance(self.anchor_retries, Integral) or self.anchor_retries < 0
                or self.anchor_retry_step <= 0
                or not self.anchor_weight < self.max_anchor_weight <= 1
                or not 0 < self.min_cluster_count_ratio <= self.max_cluster_count_ratio
                or not 0 <= self.max_coverage_drop <= 1
                or not 0 <= self.max_largest_cluster_share_increase <= 1
                or not 0 <= self.max_cluster_size_distribution_drift <= 1
                or not -1 <= self.min_transition_ari <= 1):
            raise ValueError("Invalid stability guard settings.")
        if self.embedder is None or self.clusterer is None:
            raise ValueError("Pass configured embedder and clusterer objects.")

        if self.supervision not in ("unsupervised", "supervised"):
            raise ValueError("supervision must be 'unsupervised' or 'supervised'.")
        supervised = self.supervision == "supervised"
        if supervised and (not isinstance(self.cv_folds, Integral) or self.cv_folds < 2
                           or self.between_limit < 1):
            raise ValueError("Supervised discovery requires cv_folds >= 2 and between_limit >= 1.")
        if supervised and self.classifier is not None and not hasattr(self.classifier, "predict_proba"):
            raise ValueError("The supervised classifier must expose predict_proba.")

        texts = self._redact(_texts(X))
        if not texts:
            raise ValueError("Pass at least one document.")
        if supervised:
            classes, labels = validate_labels(y, len(texts))
            valid_labels = np.where([bool(t.strip()) for t in texts], labels, -1)
            prompt_fixed, screen_fixed = self._split(valid_labels, self.random_state)
            if (len(np.unique(labels[prompt_fixed])) != len(classes)
                    or len(np.unique(labels[screen_fixed])) != len(classes)):
                raise ValueError("Supervised discovery needs four nonempty documents per class.")
        vectorizer = None
        if reference_matrix is None:
            vectorizer = (clone(self.reference_vectorizer) if self.reference_vectorizer is not None
                          else TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))
            reference_matrix = vectorizer.fit_transform(texts)
        elif reference_matrix.shape[0] != len(texts):
            raise ValueError("reference_matrix must have one row per document in the same order.")

        if supervised:
            reference_matrix = check_array(reference_matrix, accept_sparse="csr", dtype=float)

        def notify(step, event, **info):
            if progress_callback is not None:
                progress_callback(step, event, info)

        fitted = self._geometry(reference_matrix, baseline=True)
        anchor = fitted.reference_
        history = [DiscoveryRound(0, fitted.labels_, fitted.embedding_, ())]
        stability_history = []
        notify(0, "geometry", clusters=len(np.unique(fitted.labels_[fitted.labels_ >= 0])))
        bank, output = (), None
        reason = "completed"
        for step in progress_iter(range(1, self.n_iter + 1), desc="Discovery rounds",
                                  unit="round", enabled=self.verbose):
            seed = self.random_state + step if self.random_state is not None else None
            if supervised:
                prompt, screen = prompt_fixed, screen_fixed
            else:
                prompt, screen = self._split(fitted.labels_, seed)
            if not len(prompt):
                reason = "no groups large enough for separate prompts and screening"
                break
            lookup = {f"row-{i}": int(i) for i in prompt}
            if supervised:
                plans = class_comparisons(
                    reference_matrix, output, fitted.reference_, fitted.labels_,
                    labels, classes, prompt,
                    limit=self.between_limit, per_role=self.examples_per_role,
                    folds=self.cv_folds, seed=self.random_state, classifier=self.classifier,
                )
            else:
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
            for plan in progress_iter(plans, desc=f"Round {step}: question packets",
                                      unit="packet", enabled=self.verbose):
                if not supervised:
                    contrast = self._contrast(plan, fitted, screen, lookup)
                    if min((contrast == 0).sum(), (contrast == 1).sum()) < 2:
                        continue
                    contrasts.append(contrast)
                packet = [{**ex, "text": texts[lookup[ex["id"]]][:self.max_chars]}
                          for ex in plan["examples"]]
                shown.update(lookup[ex["id"]] for ex in packet)
                for q in self._generate(packet, plan["mode"]):
                    candidates.setdefault(q.id, q)
            if not candidates or (not supervised and not contrasts):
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
            ranking_opts = dict(cap=self.question_cap, min_evidence=self.min_evidence,
                                redundancy=self.redundancy)
            if supervised:
                ranked = rank_supervised_questions(scores, labels[screen], **ranking_opts)
            else:
                ranked = rank_features(scores, fitted.labels_[screen], contrasts=contrasts,
                                       **ranking_opts)
            if not ranked:
                reason = "no questions passed screening"
                break
            kept = tuple(pool[i] for i, _ in ranked)
            notify(step, "scoring", questions=len(kept), documents=len(texts))
            matrix = self._bank(kept).transform(texts)
            if self._blend(anchor, matrix) is None:
                reason = "no varying semantic features"
                break
            accepted = None
            for attempt in range(self.anchor_retries + 1):
                weight = min(self.anchor_weight + attempt * self.anchor_retry_step,
                             self.max_anchor_weight)
                blended = self._blend(anchor, matrix, anchor_weight=weight)
                candidate = self._geometry(blended)
                stats = self._stability(fitted, candidate)
                reasons = self._stability_reasons(stats)
                record = {"step": step, "attempt": attempt + 1, "anchor_weight": weight,
                          **stats, "accepted": not reasons, "rejection_reasons": reasons}
                stability_history.append(record)
                if not reasons:
                    accepted = (candidate, weight, stats, blended)
                    break
                if weight >= self.max_anchor_weight:
                    break
                if attempt < self.anchor_retries:
                    notify(step, "geometry_retry",
                           **{key: value for key, value in record.items() if key != "step"})
            if accepted is None:
                reason = f"stability guard rejected update {step}: {', '.join(reasons)}"
                notify(step, "geometry_rejected",
                       **{key: value for key, value in record.items() if key != "step"})
                break
            fitted, accepted_weight, stats, accepted_geometry_input = accepted
            old, new = {q.id for q in bank}, {q.id for q in kept}
            ranking = tuple((pool[i].id, score) for i, score in ranked)
            history.append(DiscoveryRound(
                step, fitted.labels_, fitted.embedding_, kept, ranking, len(set(candidates) - old),
                len(new-old), len(old-new), tuple(sorted(shown)), tuple(map(int, screen)),
                tuple((p["class_names"][0], p["class_names"][1], p["oof_confusion"])
                      for p in plans) if supervised else (),
                accepted_weight, accepted_geometry_input,
            ))
            bank, output = kept, matrix
            notify(step, "geometry", **stats, anchor_weight=accepted_weight, questions=len(kept))

        self.history_, self.stability_history_ = tuple(history), tuple(stability_history)
        self.stop_reason_, self.n_iter_ = reason, len(history) - 1
        self.vectorizer_, self.cluster_discovery_ = vectorizer, fitted
        self.cluster_labels_, self.embedding_ = fitted.labels_, fitted.embedding_
        if output is None:
            # Preserve diagnostics (including the lexical baseline) on a failed pilot.
            raise ValueError(f"No semantic update could be fitted: {reason}.")
        self.questions_, self.n_features_out_ = bank, output.shape[1]
        if supervised:
            self.classes_ = classes
        return output

    def transform_rounds(self, X, *, allow_requests=None):
        """Return step -> feature matrix for every frozen semantic bank.

        Score the union of questions once per document, in backend-sized
        chunks, and slice into each round's feature order. Step 0 is lexical
        and has no question features. No layout, clustering, or label is used.
        """
        check_is_fitted(self, "questions_")
        texts = self._redact(_texts(X))
        rounds = self.history_[1:]
        union = tuple({q.id: q for step in rounds for q in step.questions}.values())
        blocks = []
        starts = range(0, len(union), 400)
        for start in progress_iter(starts, desc="Scoring question batches", unit="batch",
                                   enabled=self.verbose):
            transformer = self._bank(union[start:start + 400])
            if allow_requests is not None:
                transformer.set_params(allow_requests=allow_requests)
            blocks.append(transformer.transform(texts))
        values = np.hstack(blocks)
        columns = {q.id: (2 * i, 2 * i + 1) for i, q in enumerate(union)}
        return {step.step: values[:, [i for q in step.questions for i in columns[q.id]]]
                for step in rounds}

    def fit(self, X, y=None, *, reference_matrix=None, progress_callback=None):
        self._fit(X, y, reference_matrix=reference_matrix, progress_callback=progress_callback)
        return self

    def fit_transform(self, X, y=None, *, reference_matrix=None, progress_callback=None):
        return self._fit(X, y, reference_matrix=reference_matrix, progress_callback=progress_callback)
