"""
data_exporter.py
----------------
Saves the three standard outputs and a domain-specific
per-status energy summary CSV.
"""

import os
from datetime import datetime

import pandas as pd


class DataExporter:
    """
    Config keys used:
        paths.output_dir              : str
        outputs.cleaned_data_filename : str
        outputs.norm_params_filename  : str
        outputs.report_filename       : str
        numeric_columns               : list
    """

    def __init__(self, config: dict):
        self.output_dir       = config["paths"]["output_dir"]
        self.cleaned_filename = config["outputs"]["cleaned_data_filename"]
        self.norm_filename    = config["outputs"]["norm_params_filename"]
        self.report_filename  = config["outputs"]["report_filename"]
        self.numeric_columns  = config["numeric_columns"]
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export_all(self, df: pd.DataFrame, analysis_results: dict) -> dict:
        print("[DataExporter] Saving outputs...")
        paths = {}
        paths["cleaned_csv"]     = self._save_cleaned_csv(df)
        paths["norm_params"]     = self._save_normalization_params(df)
        paths["energy_summary"]  = self._save_energy_summary(df)
        paths["report"]          = self._save_report(df, analysis_results)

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
        size_kb = os.path.getsize(path) / 1024
        print(f"[DataExporter] Cleaned CSV saved ({size_kb:.1f} KB) → {path}")
        return path

    def _save_normalization_params(self, df: pd.DataFrame) -> str:
        extra = ["apparent_power_va", "power_factor"]
        cols  = self.numeric_columns + [c for c in extra if c in df.columns]
        norm  = pd.DataFrame({
            "feature": cols,
            "mean":    [df[c].mean() for c in cols],
            "std":     [df[c].std()  for c in cols],
            "min":     [df[c].min()  for c in cols],
            "max":     [df[c].max()  for c in cols],
        })
        path = os.path.join(self.output_dir, self.norm_filename)
        norm.to_csv(path, index=False)
        print(f"[DataExporter] Normalization params saved → {path}")
        return path

    def _save_energy_summary(self, df: pd.DataFrame) -> str:
        """Per-status summary: sample count, total seconds, mean/max power,
        estimated energy (W·s assuming 1 sample = 1 second)."""
        summary = df.groupby("status").agg(
            n_samples=("power_w", "count"),
            mean_power_w=("power_w", "mean"),
            max_power_w=("power_w", "max"),
            std_power_w=("power_w", "std"),
            n_spikes=("is_spike", "sum"),
        ).round(6)
        summary["est_energy_Ws"] = (summary["mean_power_w"] * summary["n_samples"]).round(4)
        summary["spike_rate_pct"] = (
            summary["n_spikes"] / summary["n_samples"] * 100
        ).round(2)

        filename = "energy_summary_by_status.csv"
        path = os.path.join(self.output_dir, filename)
        summary.to_csv(path)
        print(f"[DataExporter] Energy summary saved → {path}")
        return path

    def _save_report(self, df: pd.DataFrame, results: dict) -> str:
        lines = [
            "=" * 70,
            "POWER METER PREPROCESSING PIPELINE — ANALYSIS REPORT",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
        ]

        # Overview
        ov = results.get("overview", {})
        lines += [
            "DATASET OVERVIEW",
            "-" * 40,
            f"  Samples        : {ov.get('n_samples', 'N/A'):,}",
            f"  Features       : {ov.get('n_features', 'N/A')}",
            f"  Time start     : {ov.get('time_start', 'N/A')}",
            f"  Time end       : {ov.get('time_end', 'N/A')}",
            f"  Duration       : {ov.get('duration_s', 'N/A'):.0f} s "
            f"({ov.get('duration_s', 0)/60:.1f} min)",
            f"  Sample rate    : {ov.get('sample_rate_hz', 'N/A')} Hz",
            f"  Status classes : {ov.get('n_status_classes', 'N/A')}",
            f"  Transitions    : {ov.get('n_transitions', 'N/A')}",
            f"  Spikes         : {ov.get('n_spikes', 'N/A')}",
            f"  Memory         : {ov.get('memory_mb', 'N/A')} MB",
            "",
        ]

        # Per-status stats
        ps = results.get("per_status", pd.DataFrame())
        if not ps.empty:
            lines += ["POWER (W) PER STATUS", "-" * 40]
            lines.append(f"  {'Status':<30} {'N':>6} {'Mean':>10} {'Std':>10} {'Max':>10}")
            for status, row in ps.iterrows():
                lines.append(
                    f"  {status:<30} {int(row['count']):>6} "
                    f"{row['mean']:>10.5f} {row['std']:>10.5f} {row['max']:>10.5f}"
                )
            lines.append("")

        # Spike analysis
        sp = results.get("spikes", {})
        lines += [
            "SPIKE ANALYSIS",
            "-" * 40,
            f"  Spike count        : {sp.get('n_spikes', 'N/A')}  ({sp.get('spike_rate_pct', 'N/A')}%)",
            f"  Spike mean power   : {sp.get('spike_mean_w', 'N/A')} W",
            f"  Baseline mean power: {sp.get('baseline_mean_w', 'N/A')} W",
            f"  Excess (delta)     : {sp.get('delta_w', 'N/A')} W",
            "",
        ]

        # BT overhead
        bt = results.get("bluetooth", {})
        lines += [
            "BLUETOOTH OVERHEAD",
            "-" * 40,
            f"  BT ON  mean power : {bt.get('bt_on_mean_w', 'N/A')} W  ({bt.get('bt_on_samples', 'N/A')} samples)",
            f"  BT OFF mean power : {bt.get('bt_off_mean_w', 'N/A')} W  ({bt.get('bt_off_samples', 'N/A')} samples)",
            f"  BT delta          : {bt.get('bt_delta_w', 'N/A')} W",
            "",
        ]

        # Final columns
        lines += [
            "FINAL DATASET COLUMNS",
            "-" * 40,
            *[f"  {i:>3}. {col}" for i, col in enumerate(df.columns, 1)],
            "",
            "=" * 70,
        ]

        path = os.path.join(self.output_dir, self.report_filename)
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"[DataExporter] Text report saved → {path}")
        return path