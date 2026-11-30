#!/usr/bin/env python3
"""
summarize.py — table of the SystemC-AMS results of a case study.

Reads the per-tick CSVs written by sample_sim (status "ok"/"rejected" rows are
scored predictions) and the training reports, and prints R², RMSE and MAE.

Usage:  python examples/summarize.py examples/tetuan_power
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def metrics(csv: Path):
    df = pd.read_csv(csv)
    df = df[df["status"].isin(["ok", "rejected"])]
    y = df.iloc[:, 3].to_numpy(float)
    p = df["predicted"].to_numpy(float)
    err = p - y
    r2 = 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)
    return len(y), r2, np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err))


def python_metrics(report: Path):
    text = report.read_text() if report.exists() else ""
    r2 = re.search(r"R²\s*:\s*([-\d.]+)", text)
    rmse = re.search(r"RMSE\s*:\s*([-\d.]+)", text)
    return (float(r2.group(1)) if r2 else float("nan"),
            float(rmse.group(1)) if rmse else float("nan"))


def main(case: Path) -> None:
    out = case / "outputs"
    rows = []
    for d in sorted((out / "models").glob("*")):
        csv = d / "sim_predictions.csv"
        if csv.exists():
            n, r2, rmse, mae = metrics(csv)
            py_r2, py_rmse = python_metrics(d / "training_report.txt")
            rows.append(("offline (ONNX)", d.name, n, r2, rmse, mae, f"{py_r2:.4f} / {py_rmse:.2f}"))
    for csv in sorted((out / "simulation").glob("online_*.csv")):
        n, r2, rmse, mae = metrics(csv)
        rows.append(("online", csv.stem[len("online_"):], n, r2, rmse, mae, "—"))
    if not rows:
        sys.exit(f"no results under {out}: run {case}/run.sh first")

    print(f"\n{case.name} — SystemC-AMS results\n")
    print(f"{'backend':<15} {'model':<10} {'samples':>8} {'R²':>8} {'RMSE':>10} {'MAE':>10}   Python R² / RMSE")
    print("-" * 88)
    for b, m, n, r2, rmse, mae, py in rows:
        print(f"{b:<15} {m:<10} {n:>8} {r2:>8.4f} {rmse:>10.2f} {mae:>10.2f}   {py}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
