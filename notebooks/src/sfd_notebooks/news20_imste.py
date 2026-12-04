"""Notebook helpers for reusing News20 iterative geometry in IMSTE runs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from imste import IteratedMinimumSpanningTreeEmbedder
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score

from experiments.news20.config import load_experiment, make_clusterer
from semantic_feature_discovery.cache import load_documents, load_vectors
from semantic_feature_discovery.features import feature_matrix
from semantic_feature_discovery.models import Question, decision_backend_factory, _digest


@dataclass
class News20IMSTEContext:
    experiment: object
    config: dict
    clustering: dict
    iteration: dict
    supervised: dict
    strategy: dict
    run_key: str
    output: Path

    @property
    def nb06_parameters(self):
        return {
            "n_components": self.clustering["n_components"],
            "n_epochs": self.clustering["n_epochs"],
            "n_msts": self.iteration["n_msts"],
            "mst_neighbors": min(self.iteration["mst_neighbors"],
                                 self.output_document_count - 1),
            "metric": "euclidean",
            "mst_method": "famst",
            "gravity_strength": 0.0,
            "mean_shift_iterations": 0,
            "random_state": self.config["seed"],
            "verbose": True,
        }

    output_document_count: int = 0


@dataclass
class News20GeometryRounds:
    document_ids: np.ndarray
    targets: np.ndarray
    steps: list[int]
    inputs: dict[int, np.ndarray]
    coordinates: dict[int, np.ndarray]
    labels: dict[int, np.ndarray]
    reference_name: str
    artifact: Path


def load_news20_context(root):
    """Recreate notebook 06's settings and output key from notebook 00."""
    experiment = load_experiment(root)
    config = experiment.config
    clustering = config["clustering"]
    iteration = {
        "n_iter": 3, "anchor_weight": 0.6,
        "anchor_retries": 3, "anchor_retry_step": 0.12, "max_anchor_weight": 0.9,
        "min_cluster_count_ratio": 0.5, "max_cluster_count_ratio": 1.5,
        "max_coverage_drop": 0.2, "max_largest_cluster_share_increase": 0.15,
        "max_cluster_size_distribution_drift": 0.25, "min_transition_ari": 0.05,
        "screening_per_group": 12, "min_evidence": 0.4, "redundancy": 0.15,
        "n_msts": 3, "mst_neighbors": 15,
        **{key: value for key, value in config.get("iteration", {}).items()
           if key != "feature_mode"},
    }
    supervised = {
        "prompt_strategy": "prompts/supervised_question_discovery.yaml",
        "cv_folds": 5,
        "n_estimators": 150, "min_samples_leaf": 2, "n_jobs": -1,
        **config.get("supervised", {}),
    }
    import yaml
    strategy = yaml.safe_load(
        (Path(root) / supervised["prompt_strategy"]).read_text(encoding="utf-8")
    )
    document_count = len(load_documents(experiment.dataset, "train"))
    run_key = hashlib.sha256(
        json.dumps([iteration, supervised, strategy], sort_keys=True).encode()
    ).hexdigest()[:12]
    output = experiment.root / "iterative-supervised" / run_key
    return News20IMSTEContext(
        experiment, config, clustering, iteration, supervised, strategy,
        run_key, output, document_count,
    )


def save_nb06_round_inputs(output, document_ids, targets, history):
    """Persist the accepted round matrices, embeddings, and cluster labels."""
    artifact_data = {"document_id": np.asarray(document_ids),
                     "targets": np.asarray(targets)}
    for row in history[1:]:
        if row.geometry_input is None:
            continue
        artifact_data[f"geometry_input_step_{row.step}"] = row.geometry_input
        artifact_data[f"coordinates_step_{row.step}"] = row.embedding
        artifact_data[f"labels_step_{row.step}"] = row.labels
    path = Path(output) / "imste_round_inputs.npz"
    np.savez_compressed(path, **artifact_data)
    return path


def _cache_only_feature_matrix(texts, questions, backend_factory, cache_path,
                               max_chars, document_ids):
    backend = backend_factory()
    identity = tuple(backend.cache_identity)
    if hasattr(backend, "close"):
        backend.close()
    rows_by_text = {}
    for row_ix, text in enumerate(texts):
        rows_by_text.setdefault(text[:max_chars], []).append(row_ix)
    scores = np.full((len(texts), len(questions), 3), np.nan, dtype=np.float32)
    key_locations = {}
    for text, row_ids in rows_by_text.items():
        if not text.strip():
            scores[row_ids] = (0.0, 0.0, 1.0)
            continue
        for question_ix, question in enumerate(questions):
            key = _digest((*identity, text, question.id))
            key_locations[key] = (row_ids, question_ix)
    with sqlite3.connect(cache_path) as database:
        keys = list(key_locations)
        for start in range(0, len(keys), 800):
            batch = keys[start:start + 800]
            placeholders = ",".join("?" for _ in batch)
            for key, value in database.execute(
                    f"SELECT key, value FROM scores WHERE key IN ({placeholders})", batch):
                probabilities = json.loads(value)
                if probabilities is not None:
                    row_ids, question_ix = key_locations[key]
                    scores[row_ids, question_ix] = probabilities
    missing_pairs = ~np.isfinite(scores).all(axis=2)
    return feature_matrix(scores), {
        "missing_pairs": int(missing_pairs.sum()),
        "missing_documents": int(missing_pairs.any(axis=1).sum()),
        "documents": len(document_ids),
    }


def _blend_reference(anchor, features, weight):
    finite = np.isfinite(features)
    counts = finite.sum(axis=0)
    means = np.divide(np.where(finite, features, 0).sum(axis=0), counts,
                      out=np.zeros(features.shape[1]), where=counts > 0)
    semantic = np.where(finite, features - means, 0)
    semantic = semantic[:, np.ptp(semantic, axis=0) > 1e-8]
    if not semantic.shape[1]:
        raise ValueError("Cached question scores contain no varying semantic features.")
    norm = np.sqrt(np.mean(np.sum(semantic ** 2, axis=1)))
    return np.column_stack((np.sqrt(weight) * anchor,
                            np.sqrt(1 - weight) * semantic / norm))


def load_news20_geometry(context):
    """Load NB06 geometry or rebuild it from saved questions and score cache.

    The fallback tolerates missing cached document/question scores by leaving
    them unknown. It never sends model requests.
    """
    artifact = context.output / "imste_round_inputs.npz"
    if artifact.is_file():
        with np.load(artifact, allow_pickle=False) as saved:
            document_ids, targets = saved["document_id"].copy(), saved["targets"].copy()
            steps = sorted(int(key.rsplit("_step_", 1)[1]) for key in saved.files
                           if key.startswith("geometry_input_step_"))
            inputs = {step: saved[f"geometry_input_step_{step}"].copy() for step in steps}
            coordinates = {step: saved[f"coordinates_step_{step}"].copy() for step in steps}
            labels = {step: saved[f"labels_step_{step}"].copy() for step in steps}
        return News20GeometryRounds(document_ids, targets, steps, inputs, coordinates,
                                    labels, "NB06 saved coordinates", artifact)

    docs = load_documents(context.experiment.dataset, "train")
    texts = [document["text"] for document in docs]
    document_ids = np.asarray([document["id"] for document in docs])
    targets = np.asarray([document["label"] for document in docs])
    vectors = load_vectors(context.experiment.dataset, "train")
    nonempty = np.asarray(vectors.getnnz(axis=1)).ravel() > 0
    reduced = vectors[nonempty]
    width = min(context.clustering["reference_components"], reduced.shape[1] - 1,
                int(nonempty.sum()) - 1)
    anchor_nonempty = normalize(TruncatedSVD(
        n_components=width, random_state=context.config["seed"],
    ).fit_transform(reduced))
    anchor = np.zeros((len(docs), anchor_nonempty.shape[1]), dtype=anchor_nonempty.dtype)
    anchor[nonempty] = anchor_nonempty

    decision = context.config["decision"]
    factory = decision_backend_factory(
        decision.get("provider", "openai"), model=decision.get("model"),
        base_url=decision.get("base_url"),
    )
    paths = sorted(context.output.glob("round-[1-9]*.json"))
    steps = sorted(int(path.stem.rsplit("-", 1)[1]) for path in paths)
    if not steps:
        raise FileNotFoundError(f"No saved NB06 round question banks under {context.output}")
    inputs, coordinates, labels = {}, {}, {}
    artifact_data = {"document_id": document_ids, "targets": targets}
    parameters = context.nb06_parameters
    clusterer_options = context.clustering
    for step in steps:
        saved = json.loads((context.output / f"round-{step}.json").read_text(encoding="utf-8"))
        questions = tuple(Question(q["text"], q["decision_rule"],
                                   tuple(q["yes_ids"]), tuple(q["no_ids"]))
                          for q in saved["questions"])
        features, cache_report = _cache_only_feature_matrix(
            texts, questions, factory,
            context.experiment.decisions / "decisions.sqlite",
            decision["max_chars"], document_ids,
        )
        print(f"Round {step}: missing cached scores for {cache_report['missing_pairs']:,} "
              f"question/document pairs across {cache_report['missing_documents']:,} documents; "
              "no requests made.")
        inputs[step] = _blend_reference(
            anchor, features, saved.get("train_anchor_weight") or context.iteration["anchor_weight"]
        )
        coordinates[step] = IteratedMinimumSpanningTreeEmbedder(
            **parameters
        ).fit_transform(inputs[step])
        labels[step] = np.asarray(
            make_clusterer(clusterer_options).fit_predict(coordinates[step]), dtype=int
        )
        artifact_data[f"geometry_input_step_{step}"] = inputs[step]
        artifact_data[f"coordinates_step_{step}"] = coordinates[step]
        artifact_data[f"labels_step_{step}"] = labels[step]
    np.savez_compressed(artifact, **artifact_data)
    return News20GeometryRounds(document_ids, targets, steps, inputs, coordinates,
                                labels, "NB06 cache reconstruction", artifact)


def run_news20_imste(context, rounds, parameters, runs, selected_steps):
    """Rerun IMSTE/HDBSCAN for requested parameter sets, avoiding duplicate refs."""
    reference = context.nb06_parameters
    reference_effective = IteratedMinimumSpanningTreeEmbedder(**reference).get_params()
    records = []
    for step in selected_steps:
        if step not in rounds.inputs:
            raise ValueError(f"No NB06 geometry input for step {step}; available: {rounds.steps}")
        old = rounds.labels[step]
        records.append({
            "run_ix": -1, "run": rounds.reference_name, "step": step,
            "parameters": None, "coordinates": rounds.coordinates[step], "labels": old,
            "ari": float(adjusted_rand_score(rounds.targets, old)),
            "clusters": int(np.unique(old[old >= 0]).size),
            "coverage": float(np.mean(old >= 0)),
        })
        for run_ix, run in enumerate(runs):
            params = {**parameters, **run.get("overrides", {})}
            candidate_effective = IteratedMinimumSpanningTreeEmbedder(**params).get_params()
            if candidate_effective == reference_effective:
                print(f"{run['name']} · round {step}: matches reference; skipping duplicate plot.")
                continue
            coordinates = IteratedMinimumSpanningTreeEmbedder(**params).fit_transform(
                rounds.inputs[step]
            )
            labels = np.asarray(make_clusterer(context.clustering).fit_predict(coordinates), dtype=int)
            records.append({
                "run_ix": run_ix, "run": run["name"], "step": step,
                "parameters": params, "coordinates": coordinates, "labels": labels,
                "ari": float(adjusted_rand_score(rounds.targets, labels)),
                "clusters": int(np.unique(labels[labels >= 0]).size),
                "coverage": float(np.mean(labels >= 0)),
            })
    return records


def plot_news20_imste(context, rounds, records, *, plot_size=1.0, dpi=300):
    """Plot and persist each run as adjacent cluster and target panels."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not np.isfinite(plot_size) or plot_size <= 0:
        raise ValueError("plot_size must be a positive number.")
    figsize = (12 * plot_size, 4.4 * len(records) * plot_size)
    fig, axes = plt.subplots(len(records), 2, figsize=figsize, squeeze=False)
    class_names = np.unique(rounds.targets)
    class_palette = plt.get_cmap("tab20", len(class_names))
    class_colors = {name: class_palette(i) for i, name in enumerate(class_names)}
    for row_ix, record in enumerate(records):
        points = record["coordinates"]
        if points.shape[1] > 2:
            xy = PCA(n_components=2, random_state=context.config["seed"]).fit_transform(points)
        elif points.shape[1] == 1:
            xy = np.column_stack((points[:, 0], np.zeros(len(points))))
        else:
            xy = points
        cluster_ids = np.unique(record["labels"][record["labels"] >= 0])
        cluster_palette = plt.get_cmap("turbo", max(1, len(cluster_ids)))
        cluster_colors = {label: cluster_palette(i) for i, label in enumerate(cluster_ids)}
        cluster_colors[-1] = "#b4b4b4"
        for ax, values, colors in (
                (axes[row_ix, 0], record["labels"], cluster_colors),
                (axes[row_ix, 1], rounds.targets, class_colors)):
            for value in np.unique(values):
                mask = values == value
                ax.scatter(*xy[mask].T, color=colors[value], s=13, alpha=0.76,
                           linewidths=0, rasterized=True)
            ax.set(aspect="equal", xticks=[], yticks=[])
        axes[row_ix, 0].set_title(
            f"{record['run']} · round {record['step']} · clusters | {record['clusters']} · "
            f"ARI {record['ari']:.3f} · {record['coverage']:.1%} assigned", fontsize=10)
        axes[row_ix, 1].set_title(
            f"{record['run']} · round {record['step']} · true targets", fontsize=10)
    handles = [Line2D([], [], color=color, marker="o", linestyle="none",
                      label=str(name), markersize=5)
               for name, color in class_colors.items()]
    handles.append(Line2D([], [], color="#b4b4b4", marker="o", linestyle="none",
                          label="Noise (cluster panel)", markersize=5))
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)),
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, min(.18, 1.0 / (4.4 * len(records))), 1, 1))
    output = context.experiment.root / "imste-parameter-exploration"
    output.mkdir(parents=True, exist_ok=True)
    image_path = output / "imste_cluster_vs_targets.png"
    fig.savefig(image_path, dpi=dpi, bbox_inches="tight")
    for record in records:
        np.savez_compressed(
            output / f"run-{record['run_ix']}-round-{record['step']}.npz",
            document_id=rounds.document_ids, targets=rounds.targets,
            labels=record["labels"], coordinates=record["coordinates"],
        )
    return fig, image_path, output
