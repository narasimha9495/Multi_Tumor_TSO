"""Config loading. Every script starts here so nothing is hard-coded."""

import os
import random
from pathlib import Path

import numpy as np
import yaml


class Config(dict):
    """dict with attribute access, so cfg.data.tiles_dir works."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k)
        return Config(v) if isinstance(v, dict) else v


def load(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))


def set_seed(seed):
    """Fix every source of randomness we control, and say so in the log."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def new_run_dir(cfg, name):
    """Create runs/<name>/ and copy the config into it for traceability."""
    d = Path(cfg.paths.runs_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
    return d
