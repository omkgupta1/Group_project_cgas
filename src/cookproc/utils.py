"""Small helper functions shared by all modules."""

import random
from pathlib import Path

import numpy as np
import yaml

# The project root is two folders above this file: src/cookproc/utils.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    """Read config.yaml from the project root and return it as a dictionary."""
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def project_path(relative_path: str) -> Path:
    """Turn a path from config.yaml (relative to the project root) into a full path."""
    return PROJECT_ROOT / relative_path


def set_seed(seed: int = 42) -> None:
    """Fix the random seeds so that every run gives the same results."""
    random.seed(seed)
    np.random.seed(seed)
