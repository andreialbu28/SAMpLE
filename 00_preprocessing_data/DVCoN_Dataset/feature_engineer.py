"""
feature_engineer.py
--------------------
Derives all new features from the cleaned power meter DataFrame.

Features added:
  - Temporal:   minute, second_of_minute, second_of_session
  - Boolean:    is_active_work, is_bluetooth
  - State:      status_int  (integer encoding for ML use)
  - Rolling:    rolling_mean/std/max of power_w over configurable windows
  - Spike:      is_spike flag using z-score threshold
  - Derived:    apparent_power_va  (V × I, vs measured power_w)
                power_factor       (power_w / apparent_power_va)
                state_change       (1 when status transitions)
                seconds_in_state   (seconds elapsed within current status run)
"""

import numpy as np
import pandas as pd


class FeatureEngineer:
    """
    Config keys used:
        status_config.active_work_states  : list – canonical codes that count as "at work"
        status_config.bluetooth_states    : list – canonical codes with Bluetooth active
        feature_engineering.rolling_windows_sec  : list[int] – rolling window sizes in seconds
        feature_engineering.spike_threshold_sigma: float – z-score threshold for spike detection
    """

    STATUS_INT_MAP = {
        "NOT_AT_WORK":     0,
        "NOT_AT_WORK_BT":  1,
        "WORK_REMOTE":     2,
        "WORK_REMOTE_BT":  3,
        "WORK_OFFICE":     4,
        "WORK_OFFICE_BT":  5,
    }

    def __init__(self, config: dict):
        sc = config["status_config"]
        fe = config["feature_engineering"]
        self.active_states   = sc["active_work_states"]
        self.bt_states       = sc["bluetooth_states"]
        self.rolling_windows = fe["rolling_windows_sec"]
        self.spike_sigma     = fe["spike_threshold_sigma"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[FeatureEngineer] Starting feature engineering...")
        df = df.copy()

        df = self._add_temporal(df)
        df = self._add_status_features(df)
        df = self._add_electrical(df)
        df = self._add_rolling(df)
        df = self._add_spike_flag(df)
        df = self._add_state_change(df)
        df = self._add_seconds_in_state(df)

        new_cols = [c for c in df.columns if c not in
                    ["time", "voltage_v", "current_a", "power_w", "status", "time_sec"]]
        print(f"[FeatureEngineer] New features: {new_cols}\n")
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _add_temporal(self, df: pd.DataFrame) -> pd.DataFrame:
        df["minute"]           = (df["time_sec"] // 60).astype(int)
        df["second_of_minute"] = (df["time_sec"] % 60).astype(int)
        df["second_of_session"]= (df["time_sec"] - df["time_sec"].min()).astype(int)
        print(f"[FeatureEngineer] Temporal features added: "
              f"minute, second_of_minute, second_of_session")
        return df

    def _add_status_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["is_active_work"] = df["status"].isin(self.active_states).astype(int)
        df["is_bluetooth"]   = df["status"].isin(self.bt_states).astype(int)
        df["status_int"]     = df["status"].map(self.STATUS_INT_MAP).fillna(-1).astype(int)

        at_work_pct = df["is_active_work"].mean() * 100
        bt_pct      = df["is_bluetooth"].mean() * 100
        print(f"[FeatureEngineer] Status features: "
              f"is_active_work ({at_work_pct:.1f}% active), "
              f"is_bluetooth ({bt_pct:.1f}% BT on), status_int")
        return df

    def _add_electrical(self, df: pd.DataFrame) -> pd.DataFrame:
        df["apparent_power_va"] = df["voltage_v"] * df["current_a"]
        # Power factor: clamp to [0,1] — apparent can be slightly above measured due to noise
        df["power_factor"] = (
            df["power_w"] / df["apparent_power_va"].replace(0, float("nan"))
        ).clip(0, 1)
        print(f"[FeatureEngineer] Electrical: apparent_power_va, power_factor")
        return df

    def _add_rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        added = []
        for w in self.rolling_windows:
            roll = df["power_w"].rolling(window=w, min_periods=1)
            df[f"power_rolling_mean_{w}s"] = roll.mean()
            df[f"power_rolling_std_{w}s"]  = roll.std().fillna(0)
            df[f"power_rolling_max_{w}s"]  = roll.max()
            added += [f"mean_{w}s", f"std_{w}s", f"max_{w}s"]
        print(f"[FeatureEngineer] Rolling windows ({self.rolling_windows}s): {added}")
        return df

    def _add_spike_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        mu  = df["power_w"].mean()
        sig = df["power_w"].std()
        df["is_spike"] = (
            ((df["power_w"] - mu) / sig).abs() > self.spike_sigma
        ).astype(int)
        n_spikes = df["is_spike"].sum()
        print(f"[FeatureEngineer] Spike detection (σ={self.spike_sigma}): "
              f"{n_spikes} spikes ({n_spikes/len(df)*100:.1f}%)")
        return df

    def _add_state_change(self, df: pd.DataFrame) -> pd.DataFrame:
        df["state_change"] = (df["status"] != df["status"].shift(1)).astype(int)
        df.loc[df.index[0], "state_change"] = 0   # first row has no prior
        n_changes = df["state_change"].sum()
        print(f"[FeatureEngineer] State transitions: {n_changes}")
        return df

    def _add_seconds_in_state(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cumulative seconds elapsed within the current status run."""
        group_id = df["state_change"].cumsum()
        df["seconds_in_state"] = df.groupby(group_id).cumcount()
        print("[FeatureEngineer] seconds_in_state added")
        return df