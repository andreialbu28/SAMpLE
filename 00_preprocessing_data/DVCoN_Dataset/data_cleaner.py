"""
data_cleaner.py
---------------
Type coercion, NaN removal, and status label normalisation.

Status normalisation is the main domain-specific step:
  - Strips trailing whitespace from status strings
  - Maps the 6 raw label variants to 4 canonical codes defined in config
  - Flags rows whose status does not match any known label
"""

import pandas as pd


class DataCleaner:
    """
    Config keys used:
        numeric_columns              : list – columns to coerce to float64
        status_config.raw_to_canonical : dict – raw label → canonical code mapping
    """

    def __init__(self, config: dict):
        self.numeric_columns  = config["numeric_columns"]
        self.label_map        = config["status_config"]["raw_to_canonical"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataCleaner] Starting cleaning pipeline...")
        df = df.copy()
        df = self._convert_numerics(df)
        df = self._normalise_status(df)
        df = self._drop_invalid_rows(df)
        print(f"[DataCleaner] Clean dataset: {len(df):,} rows remaining\n")
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _convert_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataCleaner] Converting numeric columns...")
        print(f"\n  {'Column':<18} {'New NaNs':>10} {'Min':>12} {'Max':>12}")
        print("  " + "-" * 54)

        for col in self.numeric_columns:
            before = df[col].isna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            after   = df[col].isna().sum()
            new_nan = after - before
            print(f"  {col:<18} {new_nan:>10} {df[col].min():>12.6f} {df[col].max():>12.6f}")

        print()
        return df

    def _normalise_status(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map raw status strings to canonical codes.
        Strips surrounding whitespace/quotes before lookup.
        """
        print("[DataCleaner] Normalising status labels...")

        # Clean up the raw status strings
        df["status_raw"] = df["status"].str.strip()

        # Map to canonical
        df["status"] = df["status_raw"].map(self.label_map)

        # Report unmapped labels
        unknown = df[df["status"].isna()]["status_raw"].unique()
        if len(unknown):
            print(f"[DataCleaner] ⚠ Unmapped status labels ({len(unknown)}):")
            for u in unknown:
                count = (df["status_raw"] == u).sum()
                print(f"    '{u}'  ({count} rows)")
        else:
            print("[DataCleaner] All status labels mapped successfully")

        # Value counts after mapping
        counts = df["status"].value_counts()
        print("\n  Status distribution (canonical):")
        for label, n in counts.items():
            pct = n / len(df) * 100
            print(f"    {label:<30} {n:>6}  ({pct:.1f}%)")
        print()

        df = df.drop(columns=["status_raw"])
        return df

    def _drop_invalid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        initial = len(df)
        df = df.dropna(subset=self.numeric_columns + ["status"])
        removed = initial - len(df)
        print(f"[DataCleaner] Dropped {removed} rows with NaN values")
        return df