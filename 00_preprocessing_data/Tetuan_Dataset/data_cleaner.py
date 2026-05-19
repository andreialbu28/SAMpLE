"""
data_cleaner.py
---------------
Responsible for type coercion and removal of invalid rows.
All parameters are injected via the config dict.
"""

import pandas as pd


class DataCleaner:
    """
    Converts string columns to numeric types and drops rows with NaN values.

    Config keys used:
        numeric_columns : list – columns to coerce to float
    """

    def __init__(self, config: dict):
        self.numeric_columns = config["numeric_columns"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy of df."""
        print("[DataCleaner] Starting cleaning pipeline...")

        df = self._convert_numerics(df.copy())
        df = self._drop_invalid_rows(df)

        print(f"[DataCleaner] Clean dataset: {len(df)} rows remaining")
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _convert_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataCleaner] Converting numeric columns...")

        conversion_report = {}

        for col in self.numeric_columns:
            before_nan = df[col].isna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            after_nan  = df[col].isna().sum()
            new_nan    = after_nan - before_nan
            conversion_report[col] = {
                "new_nans": new_nan,
                "min": df[col].min(),
                "max": df[col].max(),
            }

        # Pretty-print the conversion summary
        print(f"\n  {'Column':<20} {'New NaNs':>10} {'Min':>14} {'Max':>14}")
        print("  " + "-" * 60)
        for col, info in conversion_report.items():
            print(
                f"  {col:<20} {info['new_nans']:>10} "
                f"{info['min']:>14.2f} {info['max']:>14.2f}"
            )
        print()

        return df

    def _drop_invalid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        initial = len(df)
        df = df.dropna()
        removed = initial - len(df)
        print(f"[DataCleaner] Dropped {removed} rows containing NaN values")
        return df