"""
data_analyzer.py
----------------
Statistical summaries and domain insights for the power meter dataset.

Analyses performed:
  1. Dataset overview       – shape, duration, sample rate, memory
  2. Statistical summary    – describe() for voltage, current, power
  3. Per-status statistics  – mean/std/min/max power per canonical state
  4. Transition analysis    – how many switches, avg duration per state
  5. Spike analysis         – count, rate, power stats of spike samples
  6. Bluetooth overhead     – mean power delta with BT on vs off
  7. Electrical efficiency  – mean power factor per state
"""

import pandas as pd
import numpy as np


class DataAnalyzer:

    SEP = "=" * 70

    def __init__(self, config: dict):
        self.numeric_columns = config["numeric_columns"]
        self.active_states   = config["status_config"]["active_work_states"]
        self.bt_states       = config["status_config"]["bluetooth_states"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, df: pd.DataFrame) -> dict:
        print(f"\n{self.SEP}")
        print("DATA ANALYSIS REPORT")
        print(self.SEP)

        results = {}
        results["overview"]       = self._dataset_overview(df)
        results["statistics"]     = self._statistical_summary(df)
        results["per_status"]     = self._per_status_stats(df)
        results["transitions"]    = self._transition_analysis(df)
        results["spikes"]         = self._spike_analysis(df)
        results["bluetooth"]      = self._bluetooth_overhead(df)
        results["power_factor"]   = self._power_factor_by_status(df)
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _dataset_overview(self, df: pd.DataFrame) -> dict:
        duration_s = df["time_sec"].max() - df["time_sec"].min()
        sample_rate = len(df) / duration_s if duration_s > 0 else float("nan")

        info = {
            "n_samples":   len(df),
            "n_features":  len(df.columns),
            "time_start":  df["time"].min(),
            "time_end":    df["time"].max(),
            "duration_s":  duration_s,
            "sample_rate_hz": round(sample_rate, 3),
            "n_status_classes": df["status"].nunique(),
            "memory_mb":   round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            "n_spikes":    int(df["is_spike"].sum()),
            "n_transitions": int(df["state_change"].sum()),
        }

        print(f"""
Dataset Overview
----------------
  Samples           : {info['n_samples']:,}
  Features          : {info['n_features']}
  Time start        : {info['time_start']}
  Time end          : {info['time_end']}
  Duration          : {info['duration_s']:.0f} s  ({info['duration_s']/60:.1f} min)
  Sample rate       : {info['sample_rate_hz']} Hz  (~1 sample/sec)
  Status classes    : {info['n_status_classes']}
  State transitions : {info['n_transitions']}
  Spike samples     : {info['n_spikes']}
  Memory            : {info['memory_mb']} MB
""")
        return info

    def _statistical_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        extra = ["apparent_power_va", "power_factor"]
        cols  = self.numeric_columns + [c for c in extra if c in df.columns]
        summary = df[cols].describe().T
        print("Statistical Summary")
        print(summary.round(6).to_string())
        print()
        return summary

    def _per_status_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        stats = df.groupby("status")["power_w"].agg(
            count="count",
            mean="mean",
            std="std",
            min="min",
            max="max"
        ).round(5)

        print(f"\nPower (W) per Status")
        print(f"  {'Status':<30} {'N':>6} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print("  " + "-" * 78)
        for status, row in stats.iterrows():
            print(f"  {status:<30} {int(row['count']):>6} "
                  f"{row['mean']:>10.5f} {row['std']:>10.5f} "
                  f"{row['min']:>10.5f} {row['max']:>10.5f}")
        print()
        return stats

    def _transition_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """Average duration (in seconds) of each status segment."""
        group_id = df["state_change"].cumsum()
        seg_info = df.groupby(group_id).agg(
            status=("status", "first"),
            length=("status", "count")
        )
        dur_by_status = seg_info.groupby("status")["length"].agg(
            n_segments="count",
            mean_duration_s="mean",
            max_duration_s="max"
        ).round(1)

        print("State Segment Analysis")
        print(f"  {'Status':<30} {'Segments':>10} {'Avg dur (s)':>13} {'Max dur (s)':>13}")
        print("  " + "-" * 68)
        for status, row in dur_by_status.iterrows():
            print(f"  {status:<30} {int(row['n_segments']):>10} "
                  f"{row['mean_duration_s']:>13.1f} {row['max_duration_s']:>13.1f}")
        print()
        return dur_by_status

    def _spike_analysis(self, df: pd.DataFrame) -> dict:
        spikes   = df[df["is_spike"] == 1]
        baseline = df[df["is_spike"] == 0]
        info = {
            "n_spikes":          len(spikes),
            "spike_rate_pct":    round(len(spikes) / len(df) * 100, 2),
            "spike_mean_w":      round(spikes["power_w"].mean(), 5) if len(spikes) else 0,
            "spike_max_w":       round(spikes["power_w"].max(), 5)  if len(spikes) else 0,
            "baseline_mean_w":   round(baseline["power_w"].mean(), 5),
            "delta_w":           round(
                spikes["power_w"].mean() - baseline["power_w"].mean(), 5
            ) if len(spikes) else 0,
        }
        print(f"""
Spike Analysis  (|z-score| > σ threshold)
------------------------------------------
  Spike count        : {info['n_spikes']}  ({info['spike_rate_pct']}% of samples)
  Spike mean power   : {info['spike_mean_w']:.5f} W
  Spike max power    : {info['spike_max_w']:.5f} W
  Baseline mean power: {info['baseline_mean_w']:.5f} W
  Excess vs baseline : {info['delta_w']:.5f} W
""")
        return info

    def _bluetooth_overhead(self, df: pd.DataFrame) -> dict:
        bt_on  = df[df["is_bluetooth"] == 1]["power_w"]
        bt_off = df[df["is_bluetooth"] == 0]["power_w"]
        delta  = bt_on.mean() - bt_off.mean() if len(bt_on) else float("nan")
        info = {
            "bt_on_mean_w":   round(float(bt_on.mean()),  5) if len(bt_on)  else None,
            "bt_off_mean_w":  round(float(bt_off.mean()), 5) if len(bt_off) else None,
            "bt_delta_w":     round(float(delta),         5) if not pd.isna(delta) else None,
            "bt_on_samples":  len(bt_on),
            "bt_off_samples": len(bt_off),
        }
        print(f"""
Bluetooth Overhead
------------------
  BT ON  mean power : {info['bt_on_mean_w']} W  ({info['bt_on_samples']} samples)
  BT OFF mean power : {info['bt_off_mean_w']} W  ({info['bt_off_samples']} samples)
  BT delta          : {info['bt_delta_w']} W
""")
        return info

    def _power_factor_by_status(self, df: pd.DataFrame) -> pd.DataFrame:
        if "power_factor" not in df.columns:
            return pd.DataFrame()
        pf = df.groupby("status")["power_factor"].agg(
            mean_pf="mean",
            std_pf="std"
        ).round(4)
        print("Power Factor by Status")
        print(pf.to_string())
        print()
        return pf