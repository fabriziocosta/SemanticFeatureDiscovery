# Semantic Feature Discovery

Learn document representations whose features you can read. A language model proposes questions that distinguish groups of documents or clarify where a classifier gets confused. A decision model then scores those same questions on each document. The result is a compact feature matrix for classification, clustering and exploration, with a question and an evidence rule behind every pair of columns.

For example, a question such as **“Does this post describe a hardware compatibility problem?”** might yield applicability **0.90** and product **0.72**. Applicability says how much evidence the post supplies for answering the question; the product says how much support it supplies for **yes**. A post that says nothing about compatibility need not look like a clear **no**.

[Read the research white paper](docs/white-paper.md) for the method, prompt examples, pilot results and proposed experiments.


**Browser app:** [Run the local interactive studio](apps/interactive-discovery/README.md) for local text folders or ZIPs, full-width 2D maps, and human-reviewed discovery rounds.

Studio also offers a [hierarchical density tree](docs/hierarchical_density_tree.md) for larger datasets, with cross-basin parent search and minimum-size cuts.

For reusable cluster interpretation, `ClusterSummarizer` accepts cluster labels, the interleaved applicability and yes-product features, questions, and documents. It averages yes/no/insufficient-evidence probabilities without turning missing scores into “no,” and finds documents nearest the centroid in the semantic feature space. Studio uses the same class when proposing cluster titles.

## How it works

1. **Find useful contrasts.** Without labels, embed the reference vectors with iterated minimum spanning tree embedding (IMSTE), cluster them with HDBSCAN, and compare neighbouring clusters and subgroups. With labels, use cross-fitted Random Forest errors to find the class pairs the current features confuse.
2. **Propose and screen questions.** Show the generator a small packet of typical, difficult and diverse documents. Screen the proposed questions on training documents that did not appear in the prompts. Keep a user-set maximum of 100 questions by default.
3. **Score, then repeat.** Score selected questions on individual documents. Mix the question features with a lexical reference for the next discovery round. At inference, reuse the frozen question bank; no labels, new questions or clustering are required.

Each question contributes **exactly two interleaved columns**: applicability and product. The backend returns yes, no and insufficient-evidence probabilities. Applicability is yes plus no; multiplying applicability by conditional yes gives the yes probability. A refusal remains missing. The cap counts questions, so 100 questions produce at most 200 columns.

## Run the News20 experiment

From the repository root, install the package and use the same Python environment as your notebook kernel:

~~~sh
python -m pip install -e '.[notebooks,test]'
python -m pytest
~~~

Start with [00 · Configure](notebooks/00_configure_experiment.ipynb), then [01 · Prepare](notebooks/01_prepare_news20.ipynb). Notebook 00 writes `runs/experiment.yaml`; notebook 01 fetches 20 Newsgroups, fits TF–IDF on training posts only and caches both official splits. For a quick run, try `max_classes = 5` and `num_instances_per_class = 20` in notebook 00. Set either value to `None` to remove that limit. Use `SFD_CONFIG` to select a saved YAML.

| What you want to do | After 00 and 01 |
| --- | --- |
| Inspect one discovery round | [02 · Find clusters](notebooks/02_embedding_clustering.ipynb) → [03 · Generate questions](notebooks/03_discover_questions.ipynb) → [04 · Score and embed](notebooks/04_decision_features_embedding.ipynb). Notebook 04 prints a scoring cost estimate before making decisions. |
| See how unsupervised geometry changes | [05 · Iterate without labels](notebooks/05_iterative_feature_discovery.ipynb). Maps the TF–IDF baseline and each completed round. Reports training ARI and cluster coverage; the true labels are used only for evaluation and display within this notebook. |
| Test whether the features help classification | [06 · Iterate with labels](notebooks/06_supervised_iterative_feature_discovery.ipynb). Training classes guide discovery. Once all banks are frozen, the same Random Forest setup compares TF–IDF, questions alone and their combination on the official test split. Training cluster homogeneity credits pure splits. The final section plots each question by true test class, reports pairwise AUROC, and lists the strongest questions for each class (set `supervised.top_questions_per_class` in notebook 00; default 2). |

### Models and API access

Choose `MODEL_PROFILE` in [notebook 00](notebooks/00_configure_experiment.ipynb) to select all three model roles, or change any role independently with `MODEL_OVERRIDES`. Run the notebook to save the active YAML. Notebook 00 selects local Ollama by default; the Python API and CLI still default to OpenAI.

| Provider | Question generation | Decision scoring | Question embedding | API key |
| --- | --- | --- | --- | --- |
| `openai` | `gpt-6-luna` (Responses) | `gpt-6-luna` (Decisions) | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `openrouter` | `openai/gpt-6-luna` (Chat Completions) | [`typesafe/jev-1.14`](https://openrouter.ai/typesafe/jev-1.14) (Decisions) | `qwen/qwen3-embedding-4b` | `OPENROUTER_API_KEY` |
| `ollama` | `gemma4:e4b-it-q4_K_M` (local Chat Completions) | `kev:0.8b-mxfp8` (native System One) | `qwen3-embedding:0.6b` | None |

Override either model in notebook 00. Run Ollama 0.40.4 or newer and pull the configured models: `ollama pull gemma4:e4b-it-q4_K_M`, `ollama pull kev:0.8b-mxfp8`, and `ollama pull qwen3-embedding:0.6b`. To compare the larger scorer, set `MODEL_OVERRIDES = {"decision": ("ollama", "kev:9b-nvfp4")}`. Set `OLLAMA_BASE_URL` if the server is not at `http://localhost:11434/v1`. Gemma generates questions through Chat Completions; Kev scores yes, no, and insufficient evidence through `/v1/systemone`, with all uncached questions for a document in one request. OpenRouter question models must support strict JSON Schema. Scores from the two endpoints and other providers use separate caches.

With `embedding.enabled` on, notebooks 05 and 06 compare candidate and retained questions by cosine similarity, then test a representative or rewrite on training documents excluded from prompts and ranking. The supervised run uses class contrasts; the unsupervised run uses frozen cluster and subgroup contrasts. Both save an audit in `question_merges.json`. Set `embedding.enabled` to false for the score-based-only baseline. The embedder sees question text and evidence rules, not individual corpus documents.

Set `DECISION_WORKERS` near the presets in notebook 00 to cap in-flight scoring requests per process. Leave it at `None` for the model default: four for Kev 0.8B, one for Kev 9B or other local models, and six for cloud scorers. Run notebook 00 again to save the new setting as `decision.workers` for subsequent runs. With `decision.adaptive_workers: true` (default), timeouts, rate limits and temporary server failures pause new requests, cut concurrency, and retry the affected documents up to three times. Successful requests gradually restore concurrency. Credential, billing and malformed-request errors stop the run. Hundreds of workers are configurable, but sustainable throughput depends on your provider limits. Changing either concurrency setting does not invalidate model caches. Notebook 04 estimates a cold scoring run for the default Luna and Jev models.

The [unsupervised](prompts/question_discovery.yaml) and [supervised](prompts/supervised_question_discovery.yaml) prompt strategies are editable YAML files. The notebooks make live calls from notebook 03 onward when enabled. Set `SFD_RUN_MODELS=0` to prevent model requests (`SFD_RUN_OPENAI=0` still works). Notebook 03 can still plan packets; scoring and iterative notebooks require cache hits. Never put an API key in the workspace YAML.

On macOS, notebook 00 enables `credentials.openrouter_macos_keychain` so a live OpenRouter notebook can use the `openrouter.ai` generic password item when `OPENROUTER_API_KEY` is missing. The environment variable takes precedence. Disable the setting to use environment credentials only. The key is never written to experiment files or printed.

A live run sends sampled prompt text to the generator and uncached scoring inputs to the decision backend. Local caches under `data/cache/` and `runs/` are ignored by Git. Identical scoring inputs share requests without merging document rows. The question cap limits feature width, not total API spend across rounds.

## Use it from Python

`ModelSuite` is the common provider-neutral interface. Build it from notebook configuration with
`ModelSuite.from_config(config)` or set the three `ModelChoice` values independently. Use
`generate_questions(examples)`, `score_document(text, questions)`, and `embed_questions(questions)`.
Endpoint selection, response decoding and credential handling stay in the adapters.
Pass the suite to `QuestionFeatureTransformer` or `IterativeSemanticFeatureDiscovery` as
`model_suite=suite`; legacy per-role constructor options are still supported when no suite is passed.

To compare the notebook presets on the same small public News20 sample, run
`python -m experiments.news20.benchmark_models --cache <prepared-cache>` for the dry plan.
Add `--run` to make the configured calls and save measured results under `runs/`.


~~~python
from functools import partial
from getpass import getpass

from imste import IteratedMinimumSpanningTreeEmbedder
from sklearn.cluster import HDBSCAN

from semantic_feature_discovery.iterative import IterativeSemanticFeatureDiscovery
from semantic_feature_discovery.models import OpenAIDecisionsBackend

estimator = IterativeSemanticFeatureDiscovery(
    embedder=IteratedMinimumSpanningTreeEmbedder(n_components=3, random_state=42),
    clusterer=HDBSCAN(min_cluster_size=12, min_samples=5),
    supervision="supervised",
    n_iter=3,
    question_model="gpt-6-luna",
    backend_factory=partial(OpenAIDecisionsBackend, model="gpt-6-luna"),
    api_key=getpass("OpenAI API key: "),  # Omit to use OPENAI_API_KEY.
)

X_train = estimator.fit_transform(train_posts, train_labels)
X_new = estimator.transform(new_posts)
feature_names = estimator.get_feature_names_out()
~~~

For OpenRouter, set `question_provider="openrouter"` (omit `question_model` for the OpenRouter default) and `backend_factory=OpenRouterDecisionsBackend` from `semantic_feature_discovery.models`. Use `OPENROUTER_API_KEY`, or pass an explicit `api_key` only if both stages use the same provider. For Ollama, set `question_provider="ollama"` and `backend_factory=OllamaSystemOneBackend`; choose a pulled model with `question_model` and the backend's `model`. Mixed-provider runs should use provider-specific settings. Set `workers` and `adaptive_workers` directly on the estimator. The News20 CLI also accepts `--question-provider openrouter --decision-provider openrouter --workers 32` or the corresponding `ollama` values.

Set `supervision="unsupervised"` and omit `train_labels` for label-free discovery. Inspect `history_` for the question banks, training maps and cluster labels for every completed round. Use `QuestionFeatureTransformer` if you already have a bank of questions and only want to score documents. If you pass a custom backend factory together with an explicit key, the factory must accept the `api_key` keyword. Prefer environment-based credentials for estimators you plan to serialize; an explicitly supplied key is held in memory and omitted from the displayed estimator, not encrypted.

## Research status

This is a research prototype. The live 400-post unsupervised pilot aligned best with the newsgroup labels after the first semantic round; later rounds assigned more posts but did not improve that agreement. This is not a held-out result. To test whether iteration itself helps, compare one round with multiple rounds at the same question and API budgets, choose the round count on validation data, and reserve the official test split for final evaluation.

[MIT licence](LICENSE). Dataset and dependency terms are separate.
