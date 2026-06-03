"""
feature_engineer.py
--------------------
Derives all features that the LSTM training pipeline expects to find
in cleaned_power_data.csv.

The contract between preprocessing and training is declared in
config["training_contract"]["required_columns"].  This class verifies
at the end of transform() that every required column is present and
raises a clear error if any is missing — catching the exact bug that
caused dow_sin / dow_cos to be absent in run 1.

The root cause in run 1 was a naming mismatch:
  - Training config expected:  dow_sin, dow_cos
  - Preprocessing generated:  day_of_week_sin, day_of_week_cos

Fix: the cyclical encoding loop uses the feature name directly as
given in config["feature_engineering"]["cyclical_features"], so
"day_of_week" produces "day_of_week_sin" / "day_of_week_cos" —
matching the training contract.  The training config.json has been
updated correspondingly.

Features produced:
    Temporal:   hour, day_of_week, month, day_of_year
    Cyclical:   {name}_sin, {name}_cos  for each entry in cyclical_features
    Boolean:    is_weekend
    Aggregate:  total_power
    (timestamp is preserved as-is)

Config keys used:
    feature_engineering.cyclical_features  : dict {name: {period: int}}
    feature_engineering.weekend_threshold_dow : int
    power_zones                            : list
    training_contract.required_columns     : list  (used only for validation)
"""

import numpy as np
import pandas as pd


class FeatureEngineer:

    def __init__(self, config: dict):
        fe = config["feature_engineering"]
        self.cyclical_features     = fe["cyclical_features"]
        self.weekend_threshold_dow = fe["weekend_threshold_dow"]
        self.power_zones           = config["power_zones"]
        self.required_columns      = config.get(
            "training_contract", {}
        ).get("required_columns", [])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[FeatureEngineer] Starting feature engineering...")
        df = df.copy()

        df = self._add_temporal_base(df)
        df = self._add_cyclical(df)
        df = self._add_weekend_flag(df)
        df = self._add_total_power(df)

        added = [c for c in df.columns if c not in [
            "timestamp", "temp_outdoor", "humidity", "wind_speed",
            "solar_rad", "rainfall", "zone1_power", "zone2_power", "zone3_power"
        ]]
        print(f"[FeatureEngineer] Columns added: {added}")

        self._verify_contract(df)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _add_temporal_base(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract raw integer temporal components from timestamp.
        These are intermediate columns used by _add_cyclical();
        they are also kept in the output because they can be useful
        for tree-based models even without cyclical encoding.
        """
        df["hour"]        = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek   # 0=Mon, 6=Sun
        df["month"]       = df["timestamp"].dt.month
        df["day_of_year"] = df["timestamp"].dt.dayofyear
        print(f"[FeatureEngineer] Temporal base: hour, day_of_week, month, day_of_year")
        return df

    def _add_cyclical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        For each entry in config["feature_engineering"]["cyclical_features"],
        generate two columns:
            {name}_sin = sin(2π × df[name] / period)
            {name}_cos = cos(2π × df[name] / period)

        WHY CYCLICAL ENCODING?
        A raw integer feature like hour treats 23 and 0 as far apart
        numerically, but they are adjacent on the clock.  Encoding as
        (sin, cos) places them correctly on the unit circle, preserving
        circular proximity.

        Column naming convention: {name}_sin / {name}_cos
        where {name} is the key in the config dict, e.g.:
            "day_of_week" → day_of_week_sin, day_of_week_cos
            "hour"        → hour_sin, hour_cos
        This matches the training_contract required_columns exactly.
        """
        added = []
        for name, params in self.cyclical_features.items():
            period  = params["period"]
            sin_col = f"{name}_sin"
            cos_col = f"{name}_cos"

            if name not in df.columns:
                print(f"[FeatureEngineer] ⚠ Cannot encode '{name}': column not found")
                continue

            df[sin_col] = np.sin(2 * np.pi * df[name] / period)
            df[cos_col] = np.cos(2 * np.pi * df[name] / period)
            added += [sin_col, cos_col]

        print(f"[FeatureEngineer] Cyclical features: {added}")
        return df

    def _add_weekend_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        df["is_weekend"] = (
            df["day_of_week"] >= self.weekend_threshold_dow
        ).astype(int)
        weekend_pct = df["is_weekend"].mean() * 100
        print(f"[FeatureEngineer] is_weekend: {weekend_pct:.1f}% of samples")
        return df

    def _add_total_power(self, df: pd.DataFrame) -> pd.DataFrame:
        df["total_power"] = df[self.power_zones].sum(axis=1)
        print(f"[FeatureEngineer] total_power = sum({self.power_zones})")
        return df

    def _verify_contract(self, df: pd.DataFrame) -> None:
        """
        Check that every column declared in training_contract.required_columns
        is present in the output DataFrame.  Raises ValueError listing all
        missing columns so the user can fix config in one pass.
        """
        if not self.required_columns:
            return

        missing = [c for c in self.required_columns if c not in df.columns]

        if missing:
            raise ValueError(
                f"\n[FeatureEngineer] CONTRACT VIOLATION — "
                f"the following columns required by the training pipeline "
                f"are missing from cleaned_power_data.csv:\n"
                + "\n".join(f"    ✗ {c}" for c in missing)
                + f"\n\nPresent columns:\n"
                + "\n".join(f"    ✓ {c}" for c in df.columns)
            )

        print(f"[FeatureEngineer] ✓ Training contract satisfied "
              f"({len(self.required_columns)} required columns all present)")