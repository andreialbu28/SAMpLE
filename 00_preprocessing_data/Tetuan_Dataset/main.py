"""
main.py
-------
Tetuan City Power Consumption preprocessing pipeline.

Stages:
    1. Load      – CSV → DataFrame with named columns + parsed timestamps
    2. Clean     – type coercion + NaN removal
    3. Engineer  – cyclical encoding, weekend flag, total power
                   + contract verification (all training columns present)
    4. Analyze   – statistical report printed to stdout
    5. Visualize – 9-panel diagnostic figure
    6. Export    – cleaned CSV (contract-ordered), norm params, report

The cleaned CSV produced by this pipeline feeds directly into the LSTM
training pipeline.  The column contract between the two is declared once
in config.json under training_contract.required_columns, and is verified
by FeatureEngineer._verify_contract() and DataExporter._save_cleaned_csv().

Usage:
    python main.py
    python main.py --config path/to/config.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from data_loader      import DataLoader
from data_cleaner     import DataCleaner
from feature_engineer import FeatureEngineer
from data_analyzer    import DataAnalyzer
from data_visualizer  import DataVisualizer
from data_exporter    import DataExporter

SEP = "=" * 70


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)
    with open(config_path) as f:
        config = json.load(f)
    print(f"[Config] Loaded   : {config_path}")
    print(f"[Config] Dataset  : {config['paths']['dataset']}")
    print(f"[Config] Output   : {config['paths']['output_dir']}")
    return config


def banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main(config_path: str = "config.json") -> None:
    t0 = time.time()

    banner(f"TETUAN PREPROCESSING  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    config = load_config(config_path)
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)

    banner("STAGE 1 — Data Loading")
    df = DataLoader(config).load()

    banner("STAGE 2 — Data Cleaning")
    df = DataCleaner(config).clean(df)

    banner("STAGE 3 — Feature Engineering")
    df = FeatureEngineer(config).transform(df)

    banner("STAGE 4 — Statistical Analysis")
    results = DataAnalyzer(config).analyze(df)

    banner("STAGE 5 — Visualisation")
    DataVisualizer(config).plot(df)

    banner("STAGE 6 — Exporting Outputs")
    out_paths = DataExporter(config).export_all(df, results)

    elapsed = time.time() - t0
    banner("PIPELINE COMPLETE")
    print(f"""
  Elapsed     : {elapsed:.1f} s
  Final shape : {df.shape[0]:,} rows × {df.shape[1]} columns

  Outputs
  ───────────────────────────────────────
  Cleaned CSV : {out_paths['cleaned_csv']}
  Norm params : {out_paths['norm_params']}
  Report      : {out_paths['report']}

  → cleaned_power_data.csv is ready for the LSTM training pipeline.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tetuan City Power Preprocessing Pipeline"
    )
    parser.add_argument(
        "--config", type=str, default="config.json",
        help="Path to config JSON (default: config.json)"
    )
    args = parser.parse_args()
    main(config_path=args.config)