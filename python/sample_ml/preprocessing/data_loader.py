"""
data_loader.py
--------------
Loads a raw time-series CSV and parses its timestamp column.

Config keys used:
    paths.dataset
    loader.skip_rows
    loader.has_header
    loader.column_names
    loader.timestamp_formats
    loader.timestamp_column   (optional, default "timestamp")
"""

import pandas as pd


class DataLoader:

    def __init__(self, config: dict):
        self.dataset_path      = config["paths"]["dataset"]
        self.skip_rows         = config["loader"]["skip_rows"]
        self.has_header        = config["loader"]["has_header"]
        self.column_names      = config["loader"]["column_names"]
        self.timestamp_formats = config["loader"]["timestamp_formats"]
        self.timestamp_column  = config["loader"].get("timestamp_column", "timestamp")

    def load(self) -> pd.DataFrame:
        print(f"[DataLoader] Loading: {self.dataset_path}")
        df = self._read_csv()
        df = self._assign_columns(df)
        df = self._parse_timestamps(df)
        print(f"[DataLoader] Loaded {len(df):,} rows, {len(df.columns)} columns")
        print(df.head(3).to_string())
        print()
        return df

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
        # The rest of the pipeline expects the time column to be called "timestamp".
        if self.timestamp_column != "timestamp":
            df = df.rename(columns={self.timestamp_column: "timestamp"})
        return df

    def _parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[DataLoader] Parsing timestamps...")
        df["timestamp"] = df["timestamp"].apply(self._parse_single)
        invalid = df["timestamp"].isna().sum()
        if invalid:
            print(f"[DataLoader] ⚠ {invalid} timestamps failed to parse (NaT)")
        else:
            print("[DataLoader] All timestamps parsed successfully")
        return df

    def _parse_single(self, ts):
        for fmt in self.timestamp_formats:
            try:
                return pd.to_datetime(ts, format=fmt)
            except Exception:
                continue
        try:
            return pd.to_datetime(ts)
        except Exception:
            return pd.NaT