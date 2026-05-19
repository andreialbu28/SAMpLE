"""
data_exporter.py
----------------
Responsible for persisting outputs:
  - cleaned CSV
  - normalization parameters CSV
  - text report
All parameters are injected via the config dict.
"""

import os
import json
from datetime import datetime

import pandas as pd


class DataExporter:
    """
    Saves processed data and metadata to disk.

    Config keys used:
        paths.output_dir                    : str – root output directory
        outputs.cleaned_data_filename       : str – name of the cleaned CSV
        outputs.norm_params_filename        : str – name of normalization params CSV
        outputs.report_filename             : str – name of the text report
        numeric_columns                     : list – columns to normalise
        power_zones                         : list – used to label normalisation rows
    """

    def __init__(self, config: dict):
        self.output_dir           = config["paths"]["output_dir"]
        self.cleaned_filename     = config["outputs"]["cleaned_data_filename"]
        self.norm_filename        = config["outputs"]["norm_params_filename"]
        self.report_filename      = config["outputs"]["report_filename"]
        self.numeric_columns      = config["numeric_columns"]
        self.power_zones          = config["power_zones"]

        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export_all(self, df: pd.DataFrame, analysis_results: dict) -> dict:
        """Save all outputs; return a dict of {label: path}."""
        print("[DataExporter] Saving outputs...")

        paths = {}
        paths["cleaned_csv"]    = self._save_cleaned_csv(df)
        paths["norm_params"]    = self._save_normalization_params(df)
        paths["report"]         = self._save_report(df, analysis_results)

        print("[DataExporter] All outputs saved:")
        for label, p in paths.items():
            print(f"  {label:<20} → {p}")

        return paths

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save_cleaned_csv(self, df: pd.DataFrame) -> str:
        path = os.path.join(self.output_dir, self.cleaned_filename)
        df.to_csv(path, index=False)
        size_mb = os.path.getsize(path) / 1024**2
        print(f"[DataExporter] Cleaned CSV saved ({size_mb:.2f} MB) → {path}")
        return path

    def _save_normalization_params(self, df: pd.DataFrame) -> str:
        stats_cols = self.numeric_columns + ["total_power"]
        norm_params = pd.DataFrame({
            "feature": stats_cols,
            "mean":    [df[c].mean() for c in stats_cols],
            "std":     [df[c].std()  for c in stats_cols],
            "min":     [df[c].min()  for c in stats_cols],
            "max":     [df[c].max()  for c in stats_cols],
        })
        path = os.path.join(self.output_dir, self.norm_filename)
        norm_params.to_csv(path, index=False)
        print(f"[DataExporter] Normalization params saved → {path}")
        return path

    def _save_report(self, df: pd.DataFrame, results: dict) -> str:
        """Write a human-readable text report summarising analysis results."""
        path = os.path.join(self.output_dir, self.report_filename)

        lines = [
            "=" * 70,
            "PREPROCESSING PIPELINE — ANALYSIS REPORT",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
        ]

        # Overview
        ov = results.get("overview", {})
        lines += [
            "DATASET OVERVIEW",
            "-" * 40,
            f"  Samples       : {ov.get('n_samples', 'N/A'):,}",
            f"  Features      : {ov.get('n_features', 'N/A')}",
            f"  Date start    : {ov.get('date_start', 'N/A')}",
            f"  Date end      : {ov.get('date_end',   'N/A')}",
            f"  Duration      : {ov.get('duration_days', 'N/A')} days",
            f"  Missing values: {ov.get('missing_values', 'N/A')}",
            f"  Memory usage  : {ov.get('memory_mb', 'N/A')} MB",
            "",
        ]

        # Zone ranges
        lines += ["ZONE POWER RANGES", "-" * 40]
        for zone, info in results.get("zone_ranges", {}).items():
            lines.append(
                f"  {zone:<20}  min={info['min']:.2f}  mean={info['mean']:.2f}"
                f"  max={info['max']:.2f}  std={info['std']:.2f}"
            )
        lines.append("")

        # Peak hour
        ph = results.get("peak_hour", {})
        lines += [
            "PEAK HOUR ANALYSIS",
            "-" * 40,
            f"  Zone          : {ph.get('zone')}",
            f"  Peak hour     : {ph.get('peak_hour', '?'):02d}:00  →  avg {ph.get('peak_value', '?')} W",
            f"  Trough hour   : {ph.get('trough_hour', '?'):02d}:00  →  avg {ph.get('trough_value', '?')} W",
            "",
        ]

        # Weekend split
        lines += ["WEEKEND vs WEEKDAY", "-" * 40]
        for zone, info in results.get("weekend_split", {}).items():
            lines.append(
                f"  {zone:<20}  weekday={info['weekday']:.2f}  "
                f"weekend={info['weekend']:.2f}  diff={info['diff']:.2f}"
            )
        lines.append("")

        # Columns present
        lines += [
            "FINAL DATASET COLUMNS",
            "-" * 40,
            *[f"  {i:>3}. {col}" for i, col in enumerate(df.columns, 1)],
            "",
            "=" * 70,
        ]

        report_text = "\n".join(lines)

        with open(path, "w") as f:
            f.write(report_text)

        print(f"[DataExporter] Text report saved → {path}")
        return path