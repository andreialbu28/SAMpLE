"""
prepare_online.py
-----------------
Post-processing step that bridges the preprocessing output with the
online C++ simulation pipeline.

What it does:
  1. Loads cleaned_power_data.csv produced by main.py
  2. Renames day_of_week_sin/cos → dow_sin/dow_cos to match
     the column names expected by main_online.cpp
  3. Splits the data chronologically: 80% learning stream,
     20% held-out evaluation tail
  4. Writes both splits to preprocessing_phase_output/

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

    # ── 1. rename columns to match main_online.cpp ────────────────────────
    rename_map = {
        "day_of_week_sin": "dow_sin",
        "day_of_week_cos": "dow_cos",
    }
    missing = [k for k in rename_map if k not in df.columns]
    if missing:
        print(f"[ERROR] Expected columns not found: {missing}")
        print(f"        Available columns: {list(df.columns)}")
        sys.exit(1)

    df = df.rename(columns=rename_map)
    print(f"[prepare_online] Renamed: {rename_map}")

    # ── 2. chronological split ────────────────────────────────────────────
    split_idx  = int(len(df) * split_ratio)
    df_train   = df.iloc[:split_idx]
    df_test    = df.iloc[split_idx:]

    train_path = os.path.join(output_dir, "train_stream.csv")
    test_path  = os.path.join(output_dir, "test_set.csv")

    df_train.to_csv(train_path, index=False)
    df_test .to_csv(test_path,  index=False)

    print(f"[prepare_online] Split ratio : {split_ratio:.0%} / {1-split_ratio:.0%}")
    print(f"[prepare_online] Train stream: {len(df_train):,} rows → {train_path}")
    print(f"[prepare_online] Test set    : {len(df_test):,}  rows → {test_path}")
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