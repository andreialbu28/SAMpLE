"""
data_pipeline.py
----------------
Dataset-agnostic data pipeline.

Minimal config required:
    {
      "paths": { "dataset": "mydata.csv", "output_dir": "./output" },
      "data":  { "target_column": "my_target" },
      "model": { "type": "rf" }
    }

Auto-detection (all opt-out via explicit config):
  timestamp_column  – first column parseable as datetime; skipped if no
                      datetime column exists (purely numeric datasets work too)
  feature_columns   – all numeric columns except target, after exclusions
  exclude_columns   – blacklist subtracted from auto-detected features

Optional enrichment (all opt-in, absent = disabled):
  auto_cyclical     – list of {accessor, period} dicts; generates <acc>_sin
                      and <acc>_cos columns from the timestamp column.
                      accessor is any pandas .dt attribute (hour, dayofweek,
                      month, day, quarter, …)
  add_is_weekend    – bool; adds is_weekend = int(dayofweek >= 5)
  lag_target_steps  – list[int]; adds <target>_lagN columns before windowing
  rf_flatten_window – bool; exposes X_*_flat as full flattened window
                      [N, seq_len*F] instead of last timestep [N, F]

Explicit overrides (always respected when present):
  feature_columns   – whitelist; disables auto-detection entirely
  timestamp_column  – use this column name instead of auto-detecting
  sequence_length, test_size, val_size, random_seed, horizon – as before

Defaults (applied when key is absent):
  sequence_length   12
  test_size         0.15
  val_size          0.15
  batch_size        256  (from config["training"], fallback 256)
  rf_flatten_window False
  lag_target_steps  []
  auto_cyclical     []
  add_is_weekend    False

After build():
  pipeline.normalizer          – fitted Normalizer
  pipeline.n_features          – int (columns in sequence tensor)
  pipeline.feature_cols        – list[str] (final resolved feature names)
  pipeline.flat_feature_names  – list[str] (column names for flat arrays)
  pipeline.split_sizes         – dict
  pipeline.ts_col              – str or None (resolved timestamp column)
  pipeline.X_*_flat / y_*_flat – normalised flat arrays for sklearn models
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
class PowerDataset(Dataset):

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.X = torch.FloatTensor(features)
        self.y = torch.FloatTensor(targets)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
class Normalizer:

    def __init__(self):
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self._fitted  = False

    def fit(self, X_flat: np.ndarray, y_train: np.ndarray) -> None:
        self.scaler_X.fit(X_flat)
        self.scaler_y.fit(y_train.reshape(-1, 1))
        self._fitted = True

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        """Works for both [N, F] and [N, seq, F]."""
        self._check()
        if X.ndim == 3:
            n, s, f = X.shape
            return self.scaler_X.transform(X.reshape(-1, f)).reshape(n, s, f)
        return self.scaler_X.transform(X)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        self._check()
        return self.scaler_y.transform(y.reshape(-1, 1)).flatten()

    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        self._check()
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

    @property
    def feature_mean(self) -> np.ndarray:
        return self.scaler_X.mean_

    @property
    def feature_std(self) -> np.ndarray:
        return self.scaler_X.scale_

    @property
    def target_mean(self) -> float:
        return float(self.scaler_y.mean_[0])

    @property
    def target_std(self) -> float:
        return float(self.scaler_y.scale_[0])

    def _check(self):
        if not self._fitted:
            raise RuntimeError("Call Normalizer.fit() before transform().")


# ─────────────────────────────────────────────────────────────────────────────
class DataPipeline:

    # Default values applied when config keys are absent
    _DEFAULTS = {
        "sequence_length":   12,
        "test_size":         0.15,
        "val_size":          0.15,
        "rf_flatten_window": False,
        "lag_target_steps":  [],
        "auto_cyclical":     [],
        "add_is_weekend":    False,
        "exclude_columns":   [],
    }

    def __init__(self, config: dict):
        d = config.get("data", {})

        self.dataset_path = config["paths"]["dataset"]
        self.output_dir   = config["paths"]["output_dir"]
        self.target_col   = d["target_column"]          # required — always explicit

        # Timestamp column: explicit > auto-detect (None = try auto)
        self._ts_col_cfg  = d.get("timestamp_column", None)
        self.ts_col: str | None = None                  # resolved in _load()

        # Feature columns: explicit whitelist > auto-detect
        self._feat_whitelist = d.get("feature_columns", None)  # None = auto
        self.feature_cols: list[str] = []               # resolved in build()

        # Blacklist (applied only when auto-detecting)
        self.exclude_cols = d.get("exclude_columns", self._DEFAULTS["exclude_columns"])

        # Sequence / split params with defaults
        self.seq_len    = d.get("sequence_length",   self._DEFAULTS["sequence_length"])
        self.test_size  = d.get("test_size",          self._DEFAULTS["test_size"])
        self.val_size   = d.get("val_size",            self._DEFAULTS["val_size"])
        self.batch_size = config.get("training", {}).get("batch_size", 256)

        # Enrichment options
        self.auto_cyclical  = d.get("auto_cyclical",     self._DEFAULTS["auto_cyclical"])
        self.add_is_weekend = d.get("add_is_weekend",    self._DEFAULTS["add_is_weekend"])
        self.lag_steps      = d.get("lag_target_steps",  self._DEFAULTS["lag_target_steps"])
        self.rf_flatten     = d.get("rf_flatten_window", self._DEFAULTS["rf_flatten_window"])

        # State populated during build()
        self.normalizer:         Normalizer  = Normalizer()
        self.n_features:         int         = 0
        self.split_sizes:        dict        = {}
        self.target_stats:       dict        = {}
        self.flat_feature_names: list        = []

        self.X_train_flat: np.ndarray = np.array([])
        self.y_train_flat: np.ndarray = np.array([])
        self.X_val_flat:   np.ndarray = np.array([])
        self.y_val_flat:   np.ndarray = np.array([])
        self.X_test_flat:  np.ndarray = np.array([])
        self.y_test_flat:  np.ndarray = np.array([])

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def build(self) -> tuple:
        print("[DataPipeline] Starting data pipeline...")

        df = self._load()                      # sets self.ts_col
        df = self._derive_cyclical(df)         # auto_cyclical → sin/cos cols
        df = self._derive_is_weekend(df)       # add_is_weekend
        df = self._resolve_feature_cols(df)    # whitelist or auto-detect
        df = self._add_lag_features(df)        # lag_target_steps

        features, target = self._select(df)
        X, y             = self._make_sequences(features, target)
        splits           = self._split(X, y)
        X_tr, X_va, X_te, y_tr, y_va, y_te = self._normalize(*splits)

        # Flat arrays for sklearn models
        if self.rf_flatten:
            self.X_train_flat = self._flatten_window(X_tr)
            self.X_val_flat   = self._flatten_window(X_va)
            self.X_test_flat  = self._flatten_window(X_te)
            self._build_flat_names()
        else:
            self.X_train_flat = X_tr[:, -1, :]
            self.X_val_flat   = X_va[:, -1, :]
            self.X_test_flat  = X_te[:, -1, :]
            self.flat_feature_names = list(self.feature_cols)

        self.y_train_flat = y_tr
        self.y_val_flat   = y_va
        self.y_test_flat  = y_te

        loaders   = self._make_loaders(X_tr, X_va, X_te, y_tr, y_va, y_te)
        flat_ncols = self.X_train_flat.shape[1]

        print(f"""
[DataPipeline] Pipeline complete
  Target        : {self.target_col}
  Timestamp col : {self.ts_col or 'none'}
  Features      : {self.n_features}  (columns in sequence)
  Flat cols     : {flat_ncols}  {'(window flattened)' if self.rf_flatten else '(last timestep)'}
  Seq length    : {self.seq_len}
  Lag steps     : {self.lag_steps if self.lag_steps else 'none'}
  Train         : {self.split_sizes['train']:,}
  Validation    : {self.split_sizes['val']:,}
  Test          : {self.split_sizes['test']:,}
  Target mean   : {self.normalizer.target_mean:.4f}  std: {self.normalizer.target_std:.4f}
""")
        return loaders

    # ------------------------------------------------------------------
    # Loading & timestamp detection
    # ------------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        print(f"[DataPipeline] Loading: {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        print(f"[DataPipeline] Raw shape: {df.shape}  |  columns: {df.columns.tolist()}")

        # Resolve timestamp column
        self.ts_col = self._resolve_timestamp_col(df)

        if self.ts_col:
            df[self.ts_col] = pd.to_datetime(df[self.ts_col])
            df = df.sort_values(self.ts_col).reset_index(drop=True)
            print(f"[DataPipeline] Timestamp : '{self.ts_col}'  "
                  f"{df[self.ts_col].min()} → {df[self.ts_col].max()}")
        else:
            print("[DataPipeline] No timestamp column found — assuming rows are ordered.")

        return df

    def _resolve_timestamp_col(self, df: pd.DataFrame) -> str | None:
        """
        1. Use explicit config value if provided.
        2. Auto-detect: first column whose name suggests a timestamp
           OR whose values are parseable as datetime.
        3. Return None if nothing found (purely numeric dataset).
        """
        if self._ts_col_cfg:
            if self._ts_col_cfg in df.columns:
                return self._ts_col_cfg
            raise ValueError(
                f"[DataPipeline] timestamp_column '{self._ts_col_cfg}' "
                f"not found in CSV. Columns: {df.columns.tolist()}"
            )

        # Heuristic: columns already parsed as datetime by pandas
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                print(f"[DataPipeline] Auto-detected timestamp: '{col}' (datetime dtype)")
                return col

        # Heuristic: try parsing object/string columns
        hint_words = {"time", "date", "timestamp", "ts", "datetime", "dt"}
        for col in df.columns:
            if any(w in col.lower() for w in hint_words):
                try:
                    pd.to_datetime(df[col].head(10))
                    print(f"[DataPipeline] Auto-detected timestamp: '{col}' (name heuristic)")
                    return col
                except Exception:
                    pass

        # Last resort: try every object/string column
        for col in df.select_dtypes(include=["object"]).columns:
            try:
                pd.to_datetime(df[col].head(20))
                print(f"[DataPipeline] Auto-detected timestamp: '{col}' (parse attempt)")
                return col
            except Exception:
                pass

        print("[DataPipeline] No timestamp column detected.")
        return None

    # ------------------------------------------------------------------
    # Feature column resolution
    # ------------------------------------------------------------------

    def _resolve_feature_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._feat_whitelist is not None:
            # Explicit whitelist — use as-is (legacy behaviour)
            self.feature_cols = list(self._feat_whitelist)
            # Append any lag columns that were added after the whitelist was set
            for col in df.columns:
                if col.startswith(f"{self.target_col}_lag") and col not in self.feature_cols:
                    self.feature_cols.append(col)
            print(f"[DataPipeline] Feature columns (explicit): {self.feature_cols}")
            return df

        # Auto-detect: all numeric columns except target, timestamp, and blacklist
        skip = {self.target_col}
        if self.ts_col:
            skip.add(self.ts_col)
        skip.update(self.exclude_cols)

        self.feature_cols = [
            c for c in df.columns
            if c not in skip
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        print(f"[DataPipeline] Feature columns (auto-detected, {len(self.feature_cols)}): "
              f"{self.feature_cols}")
        return df

    # ------------------------------------------------------------------
    # Cyclical feature derivation
    # ------------------------------------------------------------------

    def _derive_cyclical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        auto_cyclical: list of {accessor, period} dicts.
        Generates <accessor>_sin and <accessor>_cos from self.ts_col.
        accessor is any pandas .dt attribute: hour, dayofweek, month, day, quarter, …
        """
        if not self.auto_cyclical:
            return df
        if not self.ts_col:
            print("[DataPipeline] ⚠ auto_cyclical declared but no timestamp column found — skipping.")
            return df

        generated = []
        for entry in self.auto_cyclical:
            accessor = entry["accessor"]
            period   = entry["period"]
            try:
                vals  = getattr(df[self.ts_col].dt, accessor).values.astype(float)
                angle = 2 * np.pi * vals / period
                sin_col = f"{accessor}_sin"
                cos_col = f"{accessor}_cos"
                df[sin_col] = np.sin(angle).astype(np.float32)
                df[cos_col] = np.cos(angle).astype(np.float32)
                generated += [sin_col, cos_col]
            except AttributeError:
                print(f"[DataPipeline] ⚠ accessor '{accessor}' not valid for .dt — skipping.")

        print(f"[DataPipeline] Auto-cyclical generated: {generated}")
        return df

    def _derive_is_weekend(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.add_is_weekend:
            return df
        if not self.ts_col:
            print("[DataPipeline] ⚠ add_is_weekend=true but no timestamp column — skipping.")
            return df
        df["is_weekend"] = (df[self.ts_col].dt.dayofweek >= 5).astype(np.float32)
        print("[DataPipeline] Added: is_weekend")
        return df

    # ------------------------------------------------------------------
    # Lag target features
    # ------------------------------------------------------------------

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.lag_steps:
            return df

        lag_cols = []
        for k in self.lag_steps:
            col       = f"{self.target_col}_lag{k}"
            df[col]   = df[self.target_col].shift(k)
            lag_cols.append(col)
            # Append to feature_cols if not already present
            if col not in self.feature_cols:
                self.feature_cols.append(col)

        n_before = len(df)
        df = df.dropna(subset=lag_cols).reset_index(drop=True)
        print(f"[DataPipeline] Lag features added : {lag_cols}")
        print(f"[DataPipeline] Rows dropped (NaN lag heads): {n_before - len(df)}")
        return df

    # ------------------------------------------------------------------
    # Flat window helpers
    # ------------------------------------------------------------------

    def _flatten_window(self, X: np.ndarray) -> np.ndarray:
        """[N, seq_len, F] → [N, F * seq_len], feature-major order."""
        N, S, F = X.shape
        return X.transpose(0, 2, 1).reshape(N, F * S)

    def _build_flat_names(self) -> None:
        """lag0 = most recent timestep, lag(seq_len-1) = oldest."""
        names = []
        for feat in self.feature_cols:
            for t in range(self.seq_len):
                lag = self.seq_len - 1 - t
                names.append(f"{feat}_lag{lag}")
        self.flat_feature_names = names

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _select(self, df: pd.DataFrame) -> tuple:
        # Verify all feature cols are present
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"[DataPipeline] Feature columns not found in DataFrame: {missing}\n"
                f"Available: {df.columns.tolist()}"
            )
        print(f"[DataPipeline] Final features ({len(self.feature_cols)}): {self.feature_cols}")
        self.n_features = len(self.feature_cols)

        target = df[self.target_col].values.astype(np.float32)
        self.target_stats = {
            "min":  float(target.min()),
            "mean": float(target.mean()),
            "max":  float(target.max()),
        }
        print(f"[DataPipeline] Target '{self.target_col}': "
              f"min={self.target_stats['min']:.2f}  "
              f"mean={self.target_stats['mean']:.2f}  "
              f"max={self.target_stats['max']:.2f}")
        return df[self.feature_cols].values.astype(np.float32), target

    def _make_sequences(self, features: np.ndarray, target: np.ndarray) -> tuple:
        print(f"[DataPipeline] Building sequences (window={self.seq_len})...")
        n, f  = features.shape
        n_seq = n - self.seq_len
        row, item = features.strides
        X = np.lib.stride_tricks.as_strided(
            features,
            shape   = (n_seq, self.seq_len, f),
            strides = (row, row, item),
        ).copy()
        y = target[self.seq_len : n_seq + self.seq_len]
        print(f"[DataPipeline] Sequences: X={X.shape}  y={y.shape}")
        return X, y

    def _split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        n       = len(y)
        n_test  = int(n * self.test_size)
        n_val   = int(n * self.val_size)
        n_train = n - n_test - n_val

        X_tr = X[:n_train];                   y_tr = y[:n_train]
        X_va = X[n_train:n_train + n_val];    y_va = y[n_train:n_train + n_val]
        X_te = X[n_train + n_val:];           y_te = y[n_train + n_val:]

        self.split_sizes = {"train": n_train, "val": n_val, "test": len(y_te)}
        print(f"[DataPipeline] Split → train={n_train:,}  val={n_val:,}  test={len(y_te):,}")
        return X_tr, X_va, X_te, y_tr, y_va, y_te

    def _normalize(self, X_tr, X_va, X_te, y_tr, y_va, y_te) -> tuple:
        print("[DataPipeline] Fitting normalizer on training split...")
        n, s, f = X_tr.shape
        self.normalizer.fit(X_tr.reshape(-1, f), y_tr)

        X_tr = self.normalizer.transform_X(X_tr)
        X_va = self.normalizer.transform_X(X_va)
        X_te = self.normalizer.transform_X(X_te)
        y_tr = self.normalizer.transform_y(y_tr)
        y_va = self.normalizer.transform_y(y_va)
        y_te = self.normalizer.transform_y(y_te)

        print("[DataPipeline] Normalization complete")
        return X_tr, X_va, X_te, y_tr, y_va, y_te

    def _make_loaders(self, X_tr, X_va, X_te, y_tr, y_va, y_te) -> tuple:
        kw = dict(num_workers=0, pin_memory=True)
        return (
            TorchDataLoader(PowerDataset(X_tr, y_tr), batch_size=self.batch_size, shuffle=True,  **kw),
            TorchDataLoader(PowerDataset(X_va, y_va), batch_size=self.batch_size, shuffle=False, **kw),
            TorchDataLoader(PowerDataset(X_te, y_te), batch_size=self.batch_size, shuffle=False, **kw),
        )