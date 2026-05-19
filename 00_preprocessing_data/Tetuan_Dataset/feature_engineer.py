"""
feature_engineer.py
--------------------
Responsible for all feature derivation:
  - temporal features  (hour, day_of_week, month, day_of_year)
  - cyclical sin/cos encoding
  - weekend flag
  - total power aggregation
All parameters are injected via the config dict.
"""

import numpy as np
import pandas as pd


class FeatureEngineer:
    """
    Derives new features from the cleaned DataFrame.

    Config keys used (from config["feature_engineering"]):
        cyclical_features      : dict  – {column_name: {period: int}}
        weekend_threshold_dow  : int   – day-of-week index at which weekend starts (default 5)
    Config keys used (from config):
        power_zones            : list  – zone columns to sum into total_power
    """

    def __init__(self, config: dict):
        fe_cfg = config["feature_engineering"]
        self.cyclical_features     = fe_cfg["cyclical_features"]
        self.weekend_threshold_dow = fe_cfg["weekend_threshold_dow"]
        self.power_zones           = config["power_zones"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df enriched with derived features."""
        print("[FeatureEngineer] Starting feature engineering...")

        df = df.copy()
        df = self._add_temporal_features(df)
        df = self._add_cyclical_features(df)
        df = self._add_weekend_flag(df)
        df = self._add_total_power(df)

        new_cols = [
            c for c in df.columns
            if c not in df.columns[:len(df.columns) - 1]   # original cols
        ]
        print(f"[FeatureEngineer] Features added: {self._new_features(df)}")
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["hour"]        = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["month"]       = df["timestamp"].dt.month
        df["day_of_year"] = df["timestamp"].dt.dayofyear
        print("[FeatureEngineer] Temporal features added: hour, day_of_week, month, day_of_year")
        return df

    def _add_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        added = []
        for col, params in self.cyclical_features.items():
            period = params["period"]
            sin_col = f"{col}_sin"
            cos_col = f"{col}_cos"
            df[sin_col] = np.sin(2 * np.pi * df[col] / period)
            df[cos_col] = np.cos(2 * np.pi * df[col] / period)
            added.extend([sin_col, cos_col])
        print(f"[FeatureEngineer] Cyclical features added: {added}")
        return df

    def _add_weekend_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        df["is_weekend"] = (df["day_of_week"] >= self.weekend_threshold_dow).astype(int)
        weekend_pct = df["is_weekend"].mean() * 100
        print(f"[FeatureEngineer] Weekend flag added ({weekend_pct:.1f}% weekend samples)")
        return df

    def _add_total_power(self, df: pd.DataFrame) -> pd.DataFrame:
        df["total_power"] = df[self.power_zones].sum(axis=1)
        print(f"[FeatureEngineer] total_power = sum of {self.power_zones}")
        return df

    @staticmethod
    def _new_features(df: pd.DataFrame):
        """Return list of columns that are NOT in the original 9 raw columns."""
        raw = {
            "timestamp", "temp_outdoor", "humidity", "wind_speed",
            "solar_rad", "rainfall", "zone1_power", "zone2_power", "zone3_power"
        }
        return [c for c in df.columns if c not in raw]