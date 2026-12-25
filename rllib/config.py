"""Load run configs. A config can extend another and state only what differs."""
import copy
from pathlib import Path

import yaml


def merge(base, override):
    """Recursive merge; `override` wins."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key == "components":
            out[key] = _merge_components(out.get(key, []), value)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _merge_components(base, override):
    """Components are matched by name; setting one to null removes it."""
    merged = {name: params for item in base for name, params in item.items()}
    for item in override:
        for name, params in item.items():
            if params is None:
                merged.pop(name, None)
            else:
                merged[name] = merge(merged.get(name, {}), params)
    return [{name: params} for name, params in merged.items()]


def load_run_config(path):
    """Read a YAML config, following `extends` (relative to the file itself)."""
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text()) or {}
    parent = config.pop("extends", None)
    return merge(load_run_config(path.parent / parent), config) if parent else config
