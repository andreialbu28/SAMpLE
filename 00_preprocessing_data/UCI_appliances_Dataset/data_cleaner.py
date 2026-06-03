"""
data_cleaner.py
---------------
Type coercion and NaN removal for the Tetuan dataset.

Config keys used:
    numeric_columns
"""

import pandas as pd


class DataCleaner:

    def __init__(self, config: dict):
        self.numeric_columns = config["numeric_columns"]

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataCleaner] Starting cleaning pipeline...")
        df = self._convert_numerics(df.copy())
        df = self._drop_invalid_rows(df)
        print(f"[DataCleaner] Clean dataset: {len(df):,} rows remaining\n")
        return df

    def _convert_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        print(f"\n  {'Column':<20} {'New NaNs':>10} {'Min':>14} {'Max':>14}")
        print("  " + "-" * 60)
        for col in self.numeric_columns:
            before = df[col].isna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            new_nan = df[col].isna().sum() - before
            print(f"  {col:<20} {new_nan:>10} {df[col].min():>14.2f} {df[col].max():>14.2f}")
        print()
        return df

    def _drop_invalid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        initial = len(df)
        df = df.dropna()
        removed = initial - len(df)
        print(f"[DataCleaner] Dropped {removed} rows with NaN values")
        return df