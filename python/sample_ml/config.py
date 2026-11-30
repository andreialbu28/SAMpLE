"""JSON config loading shared by every pipeline."""

import json
from pathlib import Path


def load_config(path) -> dict:
    """
    Load a JSON config and resolve every entry of its "paths" section relative
    to the directory of the config file (absolute paths are kept as they are).
    Keys starting with "_" anywhere are comments and are kept untouched.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    with open(path) as f:
        config = json.load(f)
    base = path.resolve().parent
    for key, value in config.get("paths", {}).items():
        if isinstance(value, str) and not key.startswith("_"):
            config["paths"][key] = str((base / value).resolve())
    config["_config_path"] = str(path.resolve())
    return config
