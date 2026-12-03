"""Bounded, opt-in supervised API experiment with the notebook 01 cache."""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .dataset import CACHE_NAME
from semantic_feature_discovery.cache import load_documents
from semantic_feature_discovery.models import (
    OUTCOMES, PROVIDERS, decision_backend_factory, generate_questions, question_client,
    resolve_question_model, score_with_backend,
)
from semantic_feature_discovery.ranking import rank_features


def _sample(rows, n, rng, excluded=()):
    excluded = set(excluded)
    by_label = {}
    for row in rows:
        if row["id"] not in excluded and row["text"].strip():
            by_label.setdefault(row["label"], []).append(row)
    selected = []
    for name in sorted(by_label):
        group = by_label[name]
        if len(group) < n:
            raise ValueError(f"Not enough documents for {name}")
        selected.extend(group[i] for i in rng.choice(len(group), n, replace=False))
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache") / CACHE_NAME)
    parser.add_argument("--output", type=Path, default=Path("runs/news20"))
    parser.add_argument("--question-provider", choices=PROVIDERS, default="openai")
    parser.add_argument("--decision-provider", choices=PROVIDERS, default="openai")
    parser.add_argument("--question-model")
    parser.add_argument("--decision-model")
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument("--dev-per-class", type=int, default=5)
    parser.add_argument("--test-per-class", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="Maximum concurrent scoring requests.")
    parser.add_argument("--adaptive-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", action="store_true", help="Opt in to live model requests.")
    args = parser.parse_args(argv)
    if (not 1 <= args.candidates <= 100 or args.cap < 1 or args.examples_per_class < 1
            or args.dev_per_class < 2 or args.test_per_class < 0 or args.workers < 1):
        parser.error("Use 1–100 candidates, positive cap/examples, at least 2 dev/class, "
                     "nonnegative test/class, and positive workers.")
    if not (args.cache / "manifest.json").is_file():
        parser.error("Run notebook 01 first or point --cache at its cache.")
    rng = np.random.default_rng(args.seed)
    train = load_documents(args.cache, "train")
    discovery = _sample(train, args.examples_per_class, rng)
    screening = _sample(train, args.dev_per_class, rng, [x["id"] for x in discovery])
    test = (_sample(load_documents(args.cache, "test"), args.test_per_class, rng)
            if args.test_per_class else [])
    model = resolve_question_model(args.question_provider, args.question_model)
    backend = decision_backend_factory(args.decision_provider, model=args.decision_model)()
    print(f"Plan: 1 generation request ({args.question_provider}/{model}, {len(discovery)} examples); "
          f"up to {len(screening) + len(test)} Decisions requests ({args.decision_provider}/{backend.model}) "
          "with multiple questions per document, excluding retries.")
    if not args.run:
        print("Dry run; no text sent and no API requests made. Pass --run to proceed.")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with question_client(args.question_provider) as client:
        candidates = generate_questions(client, discovery, limit=args.candidates,
                                        model=model, provider=args.question_provider)
    with closing(backend):
        cache_path = args.output / "scores.sqlite"
        development_scores = score_with_backend(
            backend, [x["text"] for x in screening], candidates,
            cache_path=cache_path, workers=args.workers, adaptive_workers=args.adaptive_workers,
        )
        ranking = rank_features(development_scores, [x["label"] for x in screening],
                                cap=args.cap)
        if not ranking:
            raise RuntimeError("No question met the evidence and utility thresholds.")
        selected = [candidates[i] for i, _ in ranking]
        np.savez_compressed(
            args.output / "development.npz", document_id=[x["id"] for x in screening],
            question_id=[q.id for q in candidates], scores=development_scores,
        )
        if test:
            test_scores = score_with_backend(
                backend, [x["text"] for x in test], selected,
                cache_path=cache_path, workers=args.workers, adaptive_workers=args.adaptive_workers,
            )
            np.savez_compressed(
                args.output / "test.npz", document_id=[x["id"] for x in test],
                question_id=[q.id for q in selected], scores=test_scores,
            )
    (args.output / "questions.json").write_text(json.dumps({
        "question_model": model, "decision_model": backend.model,
        "question_provider": args.question_provider, "decision_provider": args.decision_provider,
        "axis_order": list(OUTCOMES), "feature_cap": args.cap, "seed": args.seed,
        "discovery_ids": [x["id"] for x in discovery],
        "candidates": [{"id": q.id, **asdict(q)} for q in candidates],
        "selected": [{"id": candidates[i].id, "ranking_score": value} for i, value in ranking],
        "test_scored": bool(test),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Kept {len(selected)} of {len(candidates)} questions. Saved to {args.output}.")


if __name__ == "__main__":
    main()
