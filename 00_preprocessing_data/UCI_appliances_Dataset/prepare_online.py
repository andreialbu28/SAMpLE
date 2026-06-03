"""
prepare_online.py
-----------------
Bridges the preprocessing output with the online C++ simulation pipeline.

What it does:
  1. Loads cleaned_appliances_data.csv produced by main.py
  2. Splits the data chronologically: 80% learning stream,
     20% held-out evaluation tail
  3. Writes both splits to preprocessing_phase_output/

No column renaming is needed — the C++ online pipeline reads
day_of_week_sin/cos directly from the preprocessing output.

Usage:
    python prepare_online.py
    python prepare_online.py --config config.json --split 0.8
"""

import argparse
import json
import os
import sys
import pandas as pd


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)
    with open(config_path) as f:
        return json.load(f)


def main(config_path: str = "config.json", split_ratio: float = 0.8) -> None:
    config     = load_config(config_path)
    output_dir = config["paths"]["output_dir"]
    cleaned    = os.path.join(output_dir,
                              config["outputs"]["cleaned_data_filename"])

    if not os.path.exists(cleaned):
        print(f"[ERROR] Cleaned CSV not found: {cleaned}")
        print("        Run main.py first.")
        sys.exit(1)

    print(f"[prepare_online] Loading {cleaned}")
    df = pd.read_csv(cleaned)
    print(f"[prepare_online] Loaded {len(df):,} rows, {len(df.columns)} columns")

    # ── chronological split ───────────────────────────────────────────────
    split_idx = int(len(df) * split_ratio)
    df_train  = df.iloc[:split_idx]
    df_test   = df.iloc[split_idx:]

    train_path = os.path.join(output_dir, "train_stream.csv")
    test_path  = os.path.join(output_dir, "test_set.csv")

    df_train.to_csv(train_path, index=False)
    df_test .to_csv(test_path,  index=False)

    print(f"[prepare_online] Split ratio : {split_ratio:.0%} / {1-split_ratio:.0%}")
    print(f"[prepare_online] Train stream: {len(df_train):,} rows → {train_path}")
    print(f"[prepare_online] Test set    : {len(df_test):,}  rows → {test_path}")
    print()

    # ── verify required online features are present ───────────────────────
    required = [
        "T_out", "RH_out", "Windspeed", "Visibility", "Tdewpoint",
        "Press_mm_hg",
        "hour_sin", "hour_cos",
        "day_of_week_sin", "day_of_week_cos",
        "month_sin", "month_cos",
        "is_weekend",
        "Appliances",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[WARNING] The following columns expected by the online "
              f"pipeline are missing from the CSV: {missing}")
    else:
        print(f"[prepare_online] ✓ All 13 online features + target present")

    print()
    print("Next step:")
    print(f"  ./build/online_sim {test_path} build/online_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare online simulation inputs from preprocessing output"
    )
    parser.add_argument("--config", default="config.json",
                        help="Path to config.json (default: config.json)")
    parser.add_argument("--split",  type=float, default=0.8,
                        help="Train fraction (default: 0.8)")
    args = parser.parse_args()
    main(config_path=args.config, split_ratio=args.split)