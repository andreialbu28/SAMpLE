"""
pipeline.py — preprocessing: raw CSV → cleaned, feature-engineered CSV.

Stages:
    1. Load      CSV → DataFrame with named columns + parsed timestamps
    2. Clean     type coercion + NaN removal
    3. Engineer  cyclical encodings, weekend flag, total power, contract check
    4. Analyze   statistical report (printed and saved)
    5. Visualize 9-panel diagnostic figure
    6. Export    cleaned CSV, normalisation statistics, report

Usage:
    from sample_ml.preprocessing import run
    run("configs/preprocessing.json")
or
    sample-ml preprocess --config configs/preprocessing.json
"""

import os
import time
from datetime import datetime

from ..config import load_config
from .data_analyzer import DataAnalyzer
from .data_cleaner import DataCleaner
from .data_exporter import DataExporter
from .data_loader import DataLoader
from .data_visualizer import DataVisualizer
from .feature_engineer import FeatureEngineer

SEP = "=" * 70


def _banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def run(config, plot: bool = True) -> dict:
    """Run the preprocessing pipeline. `config` is a path or an already-loaded dict."""
    t0 = time.time()
    if not isinstance(config, dict):
        config = load_config(config)
    _banner(f"PREPROCESSING — {config['dataset_name']}  |  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"[Config] Dataset : {config['paths']['dataset']}")
    print(f"[Config] Output  : {config['paths']['output_dir']}")
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)

    _banner("1 — Data loading")
    df = DataLoader(config).load()
    _banner("2 — Data cleaning")
    df = DataCleaner(config).clean(df)
    _banner("3 — Feature engineering")
    df = FeatureEngineer(config).transform(df)
    _banner("4 — Statistical analysis")
    results = DataAnalyzer(config).analyze(df)
    if plot:
        _banner("5 — Visualisation")
        DataVisualizer(config).plot(df)
    _banner("6 — Export")
    out_paths = DataExporter(config).export_all(df, results)

    print(f"\n  {df.shape[0]:,} rows × {df.shape[1]} columns in {time.time() - t0:.1f} s"
          f"  →  {out_paths['cleaned_csv']}")
    return out_paths
