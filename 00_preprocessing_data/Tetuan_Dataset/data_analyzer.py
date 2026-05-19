"""
data_analyzer.py
----------------
Responsible for statistical summaries and domain insights.
All parameters are injected via the config dict.
"""

import pandas as pd


class DataAnalyzer:
    """
    Computes statistics and domain-level insights on the cleaned, engineered DataFrame.

    Config keys used:
        numeric_columns         : list – columns to include in describe()
        power_zones             : list – zone column names
        insights.peak_analysis_zone : str – zone to use for peak-hour analysis
    """

    SEPARATOR = "=" * 70

    def __init__(self, config: dict):
        self.numeric_columns     = config["numeric_columns"]
        self.power_zones         = config["power_zones"]
        self.peak_zone           = config["insights"]["peak_analysis_zone"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, df: pd.DataFrame) -> dict:
        """
        Run the full analysis and return a results dict.
        Also prints a human-readable report to stdout.
        """
        print(f"\n{self.SEPARATOR}")
        print("DATA ANALYSIS REPORT")
        print(self.SEPARATOR)

        results = {}
        results["overview"]      = self._dataset_overview(df)
        results["statistics"]    = self._statistical_summary(df)
        results["zone_ranges"]   = self._zone_ranges(df)
        results["peak_hour"]     = self._peak_hour_analysis(df)
        results["weekend_split"] = self._weekend_weekday_split(df)
        results["correlations"]  = self._correlation_summary(df)

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _dataset_overview(self, df: pd.DataFrame) -> dict:
        info = {
            "n_samples":  len(df),
            "n_features": len(df.columns),
            "date_start": str(df["timestamp"].min()),
            "date_end":   str(df["timestamp"].max()),
            "duration_days": (df["timestamp"].max() - df["timestamp"].min()).days,
            "missing_values": int(df.isna().sum().sum()),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        }
        print(f"""
Dataset Overview
----------------
  Samples       : {info['n_samples']:,}
  Features      : {info['n_features']}
  Date start    : {info['date_start']}
  Date end      : {info['date_end']}
  Duration      : {info['duration_days']} days
  Missing values: {info['missing_values']}
  Memory usage  : {info['memory_mb']} MB
""")
        return info

    def _statistical_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        stats_cols = self.numeric_columns + ["total_power"]
        summary = df[stats_cols].describe().T
        print("Statistical Summary (numeric columns):")
        print(summary.to_string())
        print()
        return summary

    def _zone_ranges(self, df: pd.DataFrame) -> dict:
        ranges = {}
        print(f"\n{'Zone':<20} {'Min':>12} {'Mean':>12} {'Max':>12} {'Std':>12}")
        print("  " + "-" * 68)
        for zone in self.power_zones:
            ranges[zone] = {
                "min":  df[zone].min(),
                "mean": df[zone].mean(),
                "max":  df[zone].max(),
                "std":  df[zone].std(),
            }
            print(
                f"  {zone:<18} "
                f"{ranges[zone]['min']:>12.2f} "
                f"{ranges[zone]['mean']:>12.2f} "
                f"{ranges[zone]['max']:>12.2f} "
                f"{ranges[zone]['std']:>12.2f}"
            )
        print()
        return ranges

    def _peak_hour_analysis(self, df: pd.DataFrame) -> dict:
        hourly = df.groupby("hour")[self.peak_zone].mean()
        peak_hour  = int(hourly.idxmax())
        trough_hour = int(hourly.idxmin())
        info = {
            "zone": self.peak_zone,
            "peak_hour":   peak_hour,
            "peak_value":  round(float(hourly[peak_hour]), 2),
            "trough_hour": trough_hour,
            "trough_value":round(float(hourly[trough_hour]), 2),
        }
        print(f"""
Peak Hour Analysis  [{self.peak_zone}]
------------------------------------
  Peak hour   : {info['peak_hour']:02d}:00  →  avg {info['peak_value']:.2f} W
  Trough hour : {info['trough_hour']:02d}:00  →  avg {info['trough_value']:.2f} W
""")
        return info

    def _weekend_weekday_split(self, df: pd.DataFrame) -> dict:
        split = {}
        print(f"\n{'Zone':<20} {'Weekday avg':>14} {'Weekend avg':>14} {'Diff':>12}")
        print("  " + "-" * 62)
        for zone in self.power_zones:
            wd = df[df["is_weekend"] == 0][zone].mean()
            we = df[df["is_weekend"] == 1][zone].mean()
            split[zone] = {"weekday": round(wd, 2), "weekend": round(we, 2), "diff": round(wd - we, 2)}
            print(f"  {zone:<18} {wd:>14.2f} {we:>14.2f} {wd - we:>12.2f}")
        print()
        return split

    def _correlation_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        env_cols = ["temp_outdoor", "humidity", "wind_speed", "solar_rad", "rainfall"]
        corr = df[env_cols + self.power_zones].corr().loc[env_cols, self.power_zones]
        print("Correlation: Environmental features → Power zones")
        print(corr.round(3).to_string())
        print()
        return corr