"""
main.py
-------
Entrypoint for the preprocessing pipeline.
Reads config.json, instantiates each class, and runs the full pipeline.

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


SEPARATOR = "=" * 70


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = json.load(f)

    print(f"[Config] Loaded from: {config_path}")
    print(f"[Config] Dataset    : {config['paths']['dataset']}")
    print(f"[Config] Output dir : {config['paths']['output_dir']}")
    return config


def banner(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def main(config_path: str = "config.json"):
    start_time = time.time()

    banner("PREPROCESSING PIPELINE — START")
    print(f"  Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ----------------------------------------------------------------
    # Load config
    # ----------------------------------------------------------------
    config = load_config(config_path)

    # Ensure output directory exists
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)

    # ----------------------------------------------------------------
    # Stage 1 — Load
    # ----------------------------------------------------------------
    banner("STAGE 1 — Data Loading")
    loader = DataLoader(config)
    df = loader.load()

    # ----------------------------------------------------------------
    # Stage 2 — Clean
    # ----------------------------------------------------------------
    banner("STAGE 2 — Data Cleaning")
    cleaner = DataCleaner(config)
    df = cleaner.clean(df)

    # ----------------------------------------------------------------
    # Stage 3 — Feature Engineering
    # ----------------------------------------------------------------
    banner("STAGE 3 — Feature Engineering")
    engineer = FeatureEngineer(config)
    df = engineer.transform(df)

    # ----------------------------------------------------------------
    # Stage 4 — Analysis
    # ----------------------------------------------------------------
    banner("STAGE 4 — Statistical Analysis")
    analyzer = DataAnalyzer(config)
    results  = analyzer.analyze(df)

    # ----------------------------------------------------------------
    # Stage 5 — Visualisation
    # ----------------------------------------------------------------
    banner("STAGE 5 — Visualisation")
    visualizer = DataVisualizer(config)
    fig_path   = visualizer.plot(df)

    # ----------------------------------------------------------------
    # Stage 6 — Export
    # ----------------------------------------------------------------
    banner("STAGE 6 — Exporting Outputs")
    exporter = DataExporter(config)
    out_paths = exporter.export_all(df, results)

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    elapsed = time.time() - start_time

    banner("PIPELINE COMPLETE")
    print(f"""
  Elapsed time : {elapsed:.1f} s
  Final shape  : {df.shape[0]:,} rows × {df.shape[1]} columns

  Outputs
  -------
  Figure        : {fig_path}
  Cleaned CSV   : {out_paths['cleaned_csv']}
  Norm params   : {out_paths['norm_params']}
  Report        : {out_paths['report']}
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tetuan City Power Preprocessing Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to config JSON file (default: config.json)",
    )
    args = parser.parse_args()
    main(config_path=args.config)