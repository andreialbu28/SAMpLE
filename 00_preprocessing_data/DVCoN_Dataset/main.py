"""
main.py
-------
Entrypoint for the power meter preprocessing pipeline.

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
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        config = json.load(f)
    print(f"[Config] Loaded  : {config_path}")
    print(f"[Config] Dataset : {config['paths']['dataset']}")
    print(f"[Config] Output  : {config['paths']['output_dir']}")
    return config


def banner(title: str):
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main(config_path: str = "config.json"):
    t0 = time.time()

    banner(f"POWER METER PREPROCESSING — START  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    config = load_config(config_path)
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)

    # Stage 1 — Load
    banner("STAGE 1 — Data Loading")
    df = DataLoader(config).load()

    # Stage 2 — Clean
    banner("STAGE 2 — Data Cleaning")
    df = DataCleaner(config).clean(df)

    # Stage 3 — Feature Engineering
    banner("STAGE 3 — Feature Engineering")
    df = FeatureEngineer(config).transform(df)

    # Stage 4 — Analysis
    banner("STAGE 4 — Statistical Analysis")
    results = DataAnalyzer(config).analyze(df)

    # Stage 5 — Visualisation
    banner("STAGE 5 — Visualisation")
    fig_path = DataVisualizer(config).plot(df)

    # Stage 6 — Export
    banner("STAGE 6 — Exporting Outputs")
    out_paths = DataExporter(config).export_all(df, results)

    # Summary
    elapsed = time.time() - t0
    banner("PIPELINE COMPLETE")
    print(f"""
  Elapsed time : {elapsed:.1f} s
  Final shape  : {df.shape[0]:,} rows × {df.shape[1]} columns

  Outputs
  -------
  Figure         : {fig_path}
  Cleaned CSV    : {out_paths['cleaned_csv']}
  Norm params    : {out_paths['norm_params']}
  Energy summary : {out_paths['energy_summary']}
  Report         : {out_paths['report']}
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Power Meter Preprocessing Pipeline")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Path to config JSON (default: config.json)")
    args = parser.parse_args()
    main(config_path=args.config)