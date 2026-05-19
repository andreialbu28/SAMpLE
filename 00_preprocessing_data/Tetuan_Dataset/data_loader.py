"""
data_loader.py
--------------
Responsible for loading the raw CSV dataset and parsing timestamps.
All parameters are injected via the config dict.
"""

import pandas as pd


class DataLoader:
    """
    Loads a raw CSV dataset and parses the timestamp column.

    Config keys used (from config["loader"] and config["paths"]):
        paths.dataset           : str  – path to the CSV file
        loader.skip_rows        : int  – how many rows to skip at the top
        loader.has_header       : bool – whether the file has a native header row
        loader.column_names     : list – column names to assign after loading
        loader.timestamp_formats: list – ordered list of datetime format strings to try
    """

    def __init__(self, config: dict):
        self.dataset_path      = config["paths"]["dataset"]
        self.skip_rows         = config["loader"]["skip_rows"]
        self.has_header        = config["loader"]["has_header"]
        self.column_names      = config["loader"]["column_names"]
        self.timestamp_formats = config["loader"]["timestamp_formats"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> pd.DataFrame:
        """Load the CSV and return a DataFrame with named columns and parsed timestamps."""
        print("[DataLoader] Loading dataset from:", self.dataset_path)

        df = self._read_csv()
        df = self._assign_columns(df)
        df = self._parse_timestamps(df)

        print(f"[DataLoader] Loaded {len(df)} rows, {len(df.columns)} columns")
        self._print_preview(df)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_csv(self) -> pd.DataFrame:
        header_arg = 0 if self.has_header else None
        df = pd.read_csv(
            self.dataset_path,
            skiprows=self.skip_rows,
            header=header_arg
        )
        print(f"[DataLoader] Raw shape: {df.shape}")
        return df

    def _assign_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df.columns) != len(self.column_names):
            raise ValueError(
                f"Column count mismatch: CSV has {len(df.columns)} columns "
                f"but config defines {len(self.column_names)} names."
            )
        df.columns = self.column_names
        print(f"[DataLoader] Columns assigned: {self.column_names}")
        return df

    def _parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataLoader] Parsing timestamps...")
        df["timestamp"] = df["timestamp"].apply(self._parse_single_timestamp)
        invalid = df["timestamp"].isna().sum()
        if invalid:
            print(f"[DataLoader] ⚠ {invalid} timestamps could not be parsed (NaT)")
        else:
            print(f"[DataLoader] All timestamps parsed successfully")
        return df

    def _parse_single_timestamp(self, ts):
        for fmt in self.timestamp_formats:
            try:
                return pd.to_datetime(ts, format=fmt)
            except Exception:
                continue
        try:
            return pd.to_datetime(ts)          # generic fallback
        except Exception:
            return pd.NaT

    @staticmethod
    def _print_preview(df: pd.DataFrame, n: int = 3):
        print("[DataLoader] Preview:")
        print(df.head(n).to_string())