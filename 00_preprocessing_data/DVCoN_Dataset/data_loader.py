"""
data_loader.py
--------------
Loads the power meter CSV and parses the time column.

Dataset quirks handled here:
  - Numeric values use European decimal separator (comma: "2,18E-01")
  - Extra trailing columns of garbage after the Status field
  - Multiple status label variants (trailing spaces, "Bluetooth" suffix, etc.)
  - Time column is HH:MM:SS with no date component
"""

import io
import re
import pandas as pd


class DataLoader:
    """
    Config keys used:
        paths.dataset              : str  – path to the CSV file
        loader.skip_rows           : int  – rows to skip at the top
        loader.has_header          : bool – whether the file has a native header
        loader.column_names        : list – column names to assign (first 5 used)
        loader.time_format         : str  – strptime format for the time column
        loader.decimal_sep         : str  – decimal separator used in numerics ("," for EU)
        loader.thousands_sep       : str  – thousands separator ("." for EU)
    """

    def __init__(self, config: dict):
        self.dataset_path  = config["paths"]["dataset"]
        self.skip_rows     = config["loader"]["skip_rows"]
        self.has_header    = config["loader"]["has_header"]
        self.column_names  = config["loader"]["column_names"]   # 5 logical columns
        self.time_fmt      = config["loader"]["time_format"]
        self.decimal_sep   = config["loader"].get("decimal_sep",   ",")
        self.thousands_sep = config["loader"].get("thousands_sep", ".")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> pd.DataFrame:
        print("[DataLoader] Loading dataset from:", self.dataset_path)

        raw = self._read_raw_lines()
        df  = self._parse_lines(raw)
        df  = self._parse_time(df)

        print(f"[DataLoader] Loaded {len(df):,} rows")
        print(f"[DataLoader] Time range: {df['time'].min()} → {df['time'].max()}")
        self._print_preview(df)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_raw_lines(self) -> list[str]:
        """Read the file and strip the junk trailing columns after Status."""
        lines = []
        with open(self.dataset_path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i < self.skip_rows:
                    continue
                line = line.rstrip("\n").rstrip("\r")
                if not line.strip():
                    continue
                lines.append(line)
        print(f"[DataLoader] Raw lines read: {len(lines):,}")
        return lines

    def _parse_lines(self, lines: list[str]) -> pd.DataFrame:
        """
        Each line:  time,voltage,"current","power",status,,,,,,...
        We take the first 5 comma-separated tokens and ignore the rest.
        Quoted fields are handled manually for robustness.
        """
        records = []
        for line in lines:
            tokens = self._split_line(line)
            if len(tokens) < 5:
                continue
            time_tok  = tokens[0].strip()
            volt_tok  = self._normalise_number(tokens[1])
            curr_tok  = self._normalise_number(tokens[2])
            power_tok = self._normalise_number(tokens[3])
            status_tok = tokens[4].strip().strip('"').strip()
            records.append([time_tok, volt_tok, curr_tok, power_tok, status_tok])

        df = pd.DataFrame(records, columns=self.column_names)
        print(f"[DataLoader] Parsed {len(df):,} valid records")
        return df

    def _split_line(self, line: str) -> list[str]:
        """
        Splits a CSV line respecting double-quoted fields.
        Returns raw token strings (including surrounding quotes if any).
        """
        # Use Python's csv module logic via StringIO
        import csv
        reader = csv.reader(io.StringIO(line))
        try:
            return next(reader)
        except StopIteration:
            return []

    def _normalise_number(self, token: str) -> str:
        """
        Converts EU numeric string to Python float-parseable string.
        Examples:
            "2,18E-01"  →  "2.18E-01"
            "1,09E+00"  →  "1.09E+00"
        """
        t = token.strip().strip('"')
        # Replace comma decimal separator with dot
        t = t.replace(self.decimal_sep, ".")
        return t

    def _parse_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse the HH:MM:SS time column into timedelta (seconds from midnight)."""
        def to_seconds(ts: str) -> float:
            try:
                parts = ts.strip().split(":")
                h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
                return h * 3600 + m * 60 + s
            except Exception:
                return float("nan")

        df["time_sec"] = df["time"].apply(to_seconds)
        invalid = df["time_sec"].isna().sum()
        if invalid:
            print(f"[DataLoader] ⚠ {invalid} time values could not be parsed")
        else:
            total = df["time_sec"].max() - df["time_sec"].min()
            print(f"[DataLoader] Total recording duration: {total:.0f} s "
                  f"({total/60:.1f} min)")
        return df

    @staticmethod
    def _print_preview(df: pd.DataFrame, n: int = 4):
        print("[DataLoader] Preview:")
        print(df.head(n).to_string())
        print()