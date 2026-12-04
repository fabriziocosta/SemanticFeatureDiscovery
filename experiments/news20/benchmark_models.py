"""Compare model-preset latency on the same small, deterministic News20 sample."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from semantic_feature_discovery.cache import load_documents
from semantic_feature_discovery.model_suite import ModelChoice, ModelSuite
from semantic_feature_discovery.models import Question

from .notebook_credentials import prepare_notebook_credentials

CLASSES = ("comp.graphics", "rec.autos", "rec.sport.baseball", "sci.space")
PROPERTIES = (
    "computer graphics or visual rendering", "image file formats or conversion",
    "automotive maintenance or repair", "car purchasing or model comparison",
    "baseball players or teams", "baseball rules or game statistics",
    "spacecraft or launch vehicles", "astronomy or celestial observations",
)
BANK = tuple(Question(f"Is {topic} central to the post?",
    f"Yes when {topic} is a substantive part of the central topic. "
    "No only for central evidence that excludes it. A passing mention is insufficient.")
    for topic in PROPERTIES)
URLS_EMAILS = re.compile(r"https?://[^\s<>]+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", re.I)


def read_profiles(notebook):
    """Read the explicit dictionary, without executing notebook code."""
    cells = json.loads(notebook.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and any(getattr(x, "id", None) == "MODEL_PROFILES" for x in node.targets):
                    return ast.literal_eval(node.value)
    raise ValueError("No literal MODEL_PROFILES dictionary found.")


def sample(cache, seed):
    rows = load_documents(cache, "train")
    rng = np.random.default_rng(seed)
    prompts, docs, warmups = [], [], []
    for label in CLASSES:
        group, seen = [], set()
        for row in rows:
            if row["label"] != label:
                continue
            text = URLS_EMAILS.sub("[redacted]", row["text"]).strip()
            if 160 <= len(text) <= 1200 and text not in seen:
                seen.add(text)
                group.append({"id": row["id"], "label": label, "text": text})
        if len(group) < 8:
            raise ValueError(f"Need at least eight qualifying posts in {label}.")
        taken = [group[i] for i in rng.choice(len(group), 8, replace=False)]
        prompts.extend(taken[:2])
        docs.extend(taken[2:7])
        warmups.extend(taken[7:])
    return prompts, docs, warmups


def benchmark(suite, prompts, docs, warmups):
    # Generation and embedding include first-call/model-load overhead.
    started = perf_counter()
    questions = suite.generate_questions(prompts, limit=4, allow_empty=True)
    generation_seconds = perf_counter() - started

    started = perf_counter()
    vectors = suite.embed_questions(BANK)
    embedding_seconds = perf_counter() - started
    assert vectors.shape[0] == len(BANK) and np.isfinite(vectors).all()

    # Keep one scorer/client open, skip cache reads/writes, and separate warm-up.
    backend = suite.decision_backend()
    try:
        started = perf_counter()
        backend.score_document(warmups[0]["text"], BANK)
        warmup_seconds = perf_counter() - started
        latencies, distributions = [], []
        for row in docs:
            started = perf_counter()
            distributions.append(backend.score_document(row["text"], BANK))
            latencies.append(perf_counter() - started)
    finally:
        backend.close()
    refusals = sum(x is None for row in distributions for x in row)
    valid = [x for row in distributions for x in row if x is not None]
    assert all(len(row) == len(BANK) for row in distributions)
    assert all(len(x) == 3 and np.isfinite(x).all() and abs(sum(x) - 1) <= .01 for x in valid)
    total = sum(latencies)
    return {"question_model": suite.question_model, "decision_model": suite.decision_model,
            "embedding_model": suite.embedding_model, "generated_questions": len(questions),
            "generation_seconds": generation_seconds, "embedding_seconds": embedding_seconds,
            "embedding_dimensions": int(vectors.shape[1]), "decision_warmup_seconds": warmup_seconds,
            "decision_seconds": total, "docs_per_second": len(docs) / total,
            "median_document_seconds": float(np.median(latencies)),
            "p90_document_seconds": float(np.percentile(latencies, 90)),
            "approx_pipeline_seconds": generation_seconds + embedding_seconds + warmup_seconds + total,
            "decision_refusals": refusals}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/00_configure_experiment.ipynb"))
    parser.add_argument("--output", type=Path, default=Path("runs/profile-benchmark.json"))
    parser.add_argument("--profile", nargs="+", default=["openai", "openrouter", "ollama"],
                        choices=["openai", "openrouter", "ollama"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", action="store_true", help="Send the small public News20 sample to the selected providers.")
    args = parser.parse_args(argv)
    profiles = read_profiles(args.notebook)
    prompts, docs, warmups = sample(args.cache, args.seed)
    print(f"Plan: each profile generates from {len(prompts)} examples, embeds {len(BANK)} questions, "
          f"and scores {len(docs)} documents × {len(BANK)} fixed questions after one warm-up.", flush=True)
    if not args.run:
        return
    if "openrouter" in args.profile:
        try:
            prepare_notebook_credentials({"discovery": {"provider": "openrouter"},
                "credentials": {"openrouter_macos_keychain": True}}, "discovery", live=True)
        except RuntimeError:
            if not os.getenv("OPENROUTER_API_KEY"):
                print("OpenRouter credentials unavailable; its result will show the error.", flush=True)
    result = {"seed": args.seed, "classes": CLASSES, "documents": len(docs), "fixed_questions": len(BANK),
              "document_ids": [x["id"] for x in docs], "profiles": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for provider in args.profile:
        print(f"Running {provider} ...", flush=True)
        suite = ModelSuite(**{k: ModelChoice(provider, v) for k, v in profiles[provider].items()})
        try:
            row = benchmark(suite, prompts, docs, warmups)
        except Exception as error:
            row = {"error": type(error).__name__, "status": getattr(error, "status_code", None),
                   "code": getattr(error, "code", None)}
        result["profiles"][provider] = row
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(provider, json.dumps(row), flush=True)
    return int(any("error" in p for p in result["profiles"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
