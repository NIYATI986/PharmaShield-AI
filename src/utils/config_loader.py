"""
Loads and caches config/config.yaml so every module shares one source of
truth for paths, scoring weights, and model hyperparameters.
"""

import functools
import os
import yaml

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@functools.lru_cache(maxsize=1)
def load_config(config_path: str = None) -> dict:
    """Load the YAML config once and cache it for the process lifetime."""
    path = config_path or os.path.join(_PROJECT_ROOT, "config", "config.yaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str) -> str:
    """Resolve a path from config.yaml relative to the project root."""
    return os.path.join(_PROJECT_ROOT, relative_path)
