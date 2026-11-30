"""
data_exporter.py
----------------
Saves all preprocessing outputs.

Key responsibility: the cleaned CSV is written with EXACTLY the columns
declared in config["training_contract"]["required_columns"], in the order
they appear there, plus any extra engineered columns appended after.
This guarantees that the LSTM training pipeline can load the file without
any missing-column warnings.

Outputs:
  <cleaned_data_filename>     – full processed DataFrame (used by training)
  normalization_params.csv    – mean/std/min/max for numeric columns
  preprocessing_report.txt    – plain-text analysis summary

Config keys used:
    paths.output_dir
    outputs.*
    numeric_columns
    power_zones
    training_contract.required_columns
    dataset_name
"""

import os
from datetime import datetime

import pandas as pd


class DataExporter:

    def __init__(self, config: dict):
        self.output_dir        = config["paths"]["output_dir"]
        self.cleaned_filename  = config["outputs"]["cleaned_data_filename"]
        self.norm_filename     = config["outputs"]["norm_params_filename"]
        self.report_filename   = config["outputs"]["report_filename"]
        self.numeric_columns   = config["numeric_columns"]
        self.power_zones       = config["power_zones"]
        self.dataset_name      = config["dataset_name"]
        self.required_columns  = config.get(
            "training_contract", {}
        ).get("required_columns", [])
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export_all(self, df: pd.DataFrame, analysis_results: dict) -> dict:
        print("[DataExporter] Saving outputs...")
        paths = {}
        paths["cleaned_csv"]  = self._save_cleaned_csv(df)
        paths["norm_params"]  = self._save_normalization_params(df)
        paths["report"]       = self._save_report(df, analysis_results)

        print("[DataExporter] All outputs saved:")
        for label, p in paths.items():
            print(f"  {label:<18} → {p}")
        return paths

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save_cleaned_csv(self, df: pd.DataFrame) -> str:
        """
        Save the cleaned DataFrame.

        Column order:
          1. All required_columns (in declaration order) — this is what
             the training pipeline will read.
          2. Any remaining engineered columns appended after (for analysis).

        If a required column is somehow missing at this point, the
        FeatureEngineer contract check should have already caught it.
        We add a second safety check here.
        """
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"[DataExporter] Cannot save — required columns missing: {missing}"
            )

        # Build final column order
        extra = [c for c in df.columns if c not in self.required_columns]
        ordered_cols = self.required_columns + extra
        df_out = df[ordered_cols]

        path = os.path.join(self.output_dir, self.cleaned_filename)
        df_out.to_csv(path, index=False)
        size_mb = os.path.getsize(path) / 1024**2

        print(f"[DataExporter] Cleaned CSV saved ({size_mb:.2f} MB) → {path}")
        print(f"  Columns written: {len(ordered_cols)}")
        print(f"  Required cols  : {len(self.required_columns)}")
        print(f"  Extra cols     : {len(extra)}")
        return path

    def _save_normalization_params(self, df: pd.DataFrame) -> str:
        stats_cols = self.numeric_columns + ["total_power"]
        norm = pd.DataFrame({
            "feature": stats_cols,
            "mean":    [df[c].mean() for c in stats_cols],
            "std":     [df[c].std()  for c in stats_cols],
            "min":     [df[c].min()  for c in stats_cols],
            "max":     [df[c].max()  for c in stats_cols],
        })
        path = os.path.join(self.output_dir, self.norm_filename)
        norm.to_csv(path, index=False)
        print(f"[DataExporter] Normalization params saved → {path}")
        return path

    def _save_report(self, df: pd.DataFrame, results: dict) -> str:
        ov = results.get("overview", {})
        ph = results.get("peak_hour", {})
        bt = results.get("weekend_split", {})

        lines = [
            "=" * 70,
            f"{self.dataset_name.upper()} — PREPROCESSING REPORT",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70, "",
            "DATASET OVERVIEW", "-" * 40,
            f"  Samples       : {ov.get('n_samples', 'N/A'):,}",
            f"  Features      : {ov.get('n_features', 'N/A')}",
            f"  Date start    : {ov.get('date_start', 'N/A')}",
            f"  Date end      : {ov.get('date_end', 'N/A')}",
            f"  Duration      : {ov.get('duration_days', 'N/A')} days",
            f"  Missing vals  : {ov.get('missing_values', 'N/A')}",
            f"  Memory        : {ov.get('memory_mb', 'N/A')} MB",
            "",
            "ZONE RANGES", "-" * 40,
        ]
        for zone, info in results.get("zone_ranges", {}).items():
            lines.append(
                f"  {zone:<20} min={info['min']:.2f}  "
                f"mean={info['mean']:.2f}  max={info['max']:.2f}"
            )
        lines += [
            "",
            "PEAK HOUR ANALYSIS", "-" * 40,
            f"  Zone        : {ph.get('zone')}",
            f"  Peak hour   : {ph.get('peak_hour', '?'):02d}:00  →  {ph.get('peak_value', '?')} W",
            f"  Trough hour : {ph.get('trough_hour', '?'):02d}:00  →  {ph.get('trough_value', '?')} W",
            "",
            "WEEKEND vs WEEKDAY", "-" * 40,
        ]
        for zone, info in bt.items():
            lines.append(
                f"  {zone:<20}  weekday={info['weekday']:.2f}  "
                f"weekend={info['weekend']:.2f}  diff={info['diff']:.2f}"
            )
        lines += [
            "",
            f"TRAINING CONTRACT — COLUMNS IN {self.cleaned_filename}", "-" * 40,
            *[f"  {i:>3}. {col}" for i, col in enumerate(self.required_columns, 1)],
            "",
            "ADDITIONAL COLUMNS (non-required)", "-" * 40,
            *[f"  {i:>3}. {col}"
              for i, col in enumerate(
                  [c for c in df.columns if c not in self.required_columns], 1
              )],
            "",
            "=" * 70,
        ]

        path = os.path.join(self.output_dir, self.report_filename)
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"[DataExporter] Report saved → {path}")
        return path