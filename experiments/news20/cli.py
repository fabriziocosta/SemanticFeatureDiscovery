"""Bounded, opt-in supervised API experiment with the notebook 01 cache."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from openai import OpenAI

from .dataset import CACHE_NAME
from semantic_feature_discovery.cache import load_documents
from semantic_feature_discovery.models import (
    DECISION_MODEL, QUESTION_MODEL, OUTCOMES, generate_questions, score_documents,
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
    parser.add_argument("--question-model", default=QUESTION_MODEL)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument("--dev-per-class", type=int, default=5)
    parser.add_argument("--test-per-class", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", action="store_true", help="Opt in to live OpenAI requests.")
    args = parser.parse_args(argv)
    if (not 1 <= args.candidates <= 100 or args.cap < 1 or args.examples_per_class < 1
            or args.dev_per_class < 2 or args.test_per_class < 0 or not 1 <= args.workers <= 16):
        parser.error("Use 1–100 candidates, positive cap/examples, at least 2 dev/class, "
                     "nonnegative test/class, and 1–16 workers.")
    if not (args.cache / "manifest.json").is_file():
        parser.error("Run notebook 01 first or point --cache at its cache.")
    rng = np.random.default_rng(args.seed)
    train = load_documents(args.cache, "train")
    discovery = _sample(train, args.examples_per_class, rng)
    screening = _sample(train, args.dev_per_class, rng, [x["id"] for x in discovery])
    test = (_sample(load_documents(args.cache, "test"), args.test_per_class, rng)
            if args.test_per_class else [])
    print(f"Plan: 1 Responses request ({args.question_model}, {len(discovery)} examples); "
          f"up to {len(screening) + len(test)} Decisions requests ({DECISION_MODEL}) "
          "with multiple questions per document, excluding retries.")
    if not args.run:
        print("Dry run; no text sent and no API requests made. Pass --run to proceed.")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with OpenAI(base_url="https://api.openai.com/v1", timeout=90.0, max_retries=2) as client:
        candidates = generate_questions(client, discovery, limit=args.candidates,
                                        model=args.question_model)
        cache_path = args.output / "scores.sqlite"
        development_scores = score_documents(
            client, [x["text"] for x in screening], candidates,
            cache_path=cache_path, workers=args.workers,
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
            test_scores = score_documents(
                client, [x["text"] for x in test], selected,
                cache_path=cache_path, workers=args.workers,
            )
            np.savez_compressed(
                args.output / "test.npz", document_id=[x["id"] for x in test],
                question_id=[q.id for q in selected], scores=test_scores,
            )
    (args.output / "questions.json").write_text(json.dumps({
        "question_model": args.question_model, "decision_model": DECISION_MODEL,
        "axis_order": list(OUTCOMES), "feature_cap": args.cap, "seed": args.seed,
        "discovery_ids": [x["id"] for x in discovery],
        "candidates": [{"id": q.id, **asdict(q)} for q in candidates],
        "selected": [{"id": candidates[i].id, "ranking_score": value} for i, value in ranking],
        "test_scored": bool(test),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Kept {len(selected)} of {len(candidates)} questions. Saved to {args.output}.")


if __name__ == "__main__":
    main()
