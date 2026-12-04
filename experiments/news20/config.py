"""Shared configuration and paths for the News20 notebooks."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import yaml
from sklearn.cluster import HDBSCAN

from .dataset import cache_name
from semantic_feature_discovery.models import PROVIDERS
from semantic_feature_discovery.model_suite import ModelSuite

from .notebook_credentials import prepare_notebook_credentials


@dataclass(frozen=True)
class Experiment:
    config: dict
    dataset: Path
    root: Path

    @property
    def clusters(self):
        return self.root / "clustering"

    @property
    def discovery(self):
        return self.root / "discovery"

    @property
    def decisions(self):
        return self.root / "decisions"


def data_options(config):
    return {"max_classes": config.get("max_classes"),
            "per_class": config["num_instances_per_class"], "seed": config["seed"],
            **config["prepare"]}


def make_clusterer(options):
    """Build the News20 notebooks' HDBSCAN estimator from shared settings."""
    return HDBSCAN(
        min_samples=options["min_samples"], min_cluster_size=options["min_cluster_size"],
        cluster_selection_method=options["selection_method"], n_jobs=-1, copy=True,
    )


def live_models_enabled():
    """Provider-neutral switch, keeping the original environment flag working."""
    return all(os.getenv(key, "1") != "0" for key in ("SFD_RUN_MODELS", "SFD_RUN_OPENAI"))


def load_experiment(root, filename=None):
    root = Path(root)
    path = Path(filename or os.getenv("SFD_CONFIG", str(root / "runs/experiment.yaml")))
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise FileNotFoundError("Run notebook 00 first (or set SFD_CONFIG to an existing YAML).")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    cap = config["num_instances_per_class"]
    max_classes = config.get("max_classes")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("num_instances_per_class must be a positive integer or null.")
    if max_classes is not None and (type(max_classes) is not int or max_classes < 1):
        raise ValueError("max_classes must be a positive integer or null.")
    phase_keys = {"prepare", "clustering", "discovery", "decision", "seed",
                  "num_instances_per_class", "max_classes"}
    fingerprint = {key: config.get(key) for key in phase_keys}
    # Toggling permission to make API calls should not invalidate saved results.
    for phase in ("discovery", "decision"):
        options = config[phase]
        provider = options.get("provider", "openai")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown {phase}.provider {provider!r}; choose one of {PROVIDERS}.")
        fingerprint[phase] = {k: v for k, v in options.items() if k not in ("run_live", "adaptive_workers")}
        if provider == "openai":
            fingerprint[phase].pop("provider", None)  # Reuse existing OpenAI runs.
    embedding = config.get("embedding", {})
    if embedding.get("enabled", False):
        fingerprint["embedding"] = embedding
    # Concurrency does not change the model inputs or invalidate cached scores.
    fingerprint["decision"]["workers"] = 6  # Original default, retained for compatibility.
    # Preserve paths from the original notebook defaults after dropping the
    # obsolete feature_modes option. It is used only for cache compatibility.
    fingerprint["decision"].setdefault("feature_modes", ["product", "applicability_product"])
    # Old HDBSCAN snapshots may include a method and an unused DBSCAN radius.
    # Keep their artifact paths intact, but do not expose either as a setting.
    phase = config["clustering"]
    method = phase.pop("method", "hdbscan")
    if method != "hdbscan":
        raise ValueError(f"Unsupported clustering method {method!r}; use HDBSCAN and rerun notebook 02.")
    old_radius = phase.pop("dbscan_eps", 0.22)
    fingerprint["clustering"] = {**phase, "method": "hdbscan", "dbscan_eps": old_radius}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:12]
    files = config["paths"]
    class_tag = "all-classes" if max_classes is None else f"max-{max_classes}-classes"
    sample_tag = "all-per-class" if cap is None else f"{cap}-per-class"
    run = root / files["runs"] / f"news20-{class_tag}-{sample_tag}-{key}"
    return Experiment(config, root / files["dataset_cache"] / cache_name(**data_options(config)), run)



def make_model_suite(config, *phases, live):
    """Instantiate the common model interface and load only used credentials."""
    suite = ModelSuite.from_config(config)
    prepare_notebook_credentials(config, *phases, live=live)
    return suite
