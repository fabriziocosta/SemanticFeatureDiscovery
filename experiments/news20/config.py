"""Shared configuration and paths for the News20 notebooks."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import yaml

from .dataset import cache_name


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
    return {"per_class": config["num_instances_per_class"], "seed": config["seed"],
            **config["prepare"]}


def load_experiment(root, filename=None):
    root = Path(root)
    path = Path(filename or os.getenv("SFD_CONFIG", str(root / "runs/experiment.yaml")))
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise FileNotFoundError("Run notebook 00 first (or set SFD_CONFIG to an existing YAML).")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    cap = config["num_instances_per_class"]
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("num_instances_per_class must be a positive integer or null.")
    phase_keys = {"prepare", "clustering", "discovery", "decision", "seed", "num_instances_per_class"}
    fingerprint = {key: config[key] for key in phase_keys}
    # Toggling permission to make API calls should not invalidate saved results.
    for phase in ("discovery", "decision"):
        fingerprint[phase] = {k: v for k, v in config[phase].items() if k != "run_live"}
    # Preserve paths from the original notebook defaults after dropping the
    # obsolete feature_modes option. It is used only for cache compatibility.
    fingerprint["decision"].setdefault("feature_modes", ["product", "applicability_product"])
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:12]
    files = config["paths"]
    run = root / files["runs"] / f"news20-{'all' if cap is None else cap}-per-class-{key}"
    return Experiment(config, root / files["dataset_cache"] / cache_name(**data_options(config)), run)
