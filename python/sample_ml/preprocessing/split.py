"""
split.py — chronological split of the cleaned dataset.

The first `train_fraction` of the rows becomes train_stream.csv (optional
warm-up set of the online learners, `dataset.train_csv`), the rest becomes
test_set.csv, the stream replayed in the SystemC-AMS simulation.
Rows are never shuffled, so the test set is always in the future of the
training data.

Config: "split": {"train_fraction": 0.8} in the preprocessing config.
"""

import os
from typing import Optional

import pandas as pd

from ..config import load_config


def split(config, train_fraction: Optional[float] = None) -> dict:
    if not isinstance(config, dict):
        config = load_config(config)
    if train_fraction is None:
        train_fraction = config.get("split", {}).get("train_fraction", 0.8)
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    out_dir = config["paths"]["output_dir"]
    cleaned = os.path.join(out_dir, config["outputs"]["cleaned_data_filename"])
    if not os.path.exists(cleaned):
        raise FileNotFoundError(f"{cleaned} not found: run the preprocessing first")

    df = pd.read_csv(cleaned)
    k = int(len(df) * train_fraction)
    paths = {"train": os.path.join(out_dir, "train_stream.csv"),
             "test": os.path.join(out_dir, "test_set.csv")}
    df.iloc[:k].to_csv(paths["train"], index=False)
    df.iloc[k:].to_csv(paths["test"], index=False)
    print(f"[split] {train_fraction:.0%} / {1 - train_fraction:.0%}:  "
          f"{k:,} rows → {paths['train']}\n"
          f"[split] {len(df) - k:,} rows → {paths['test']}")
    return paths
