"""
data_pipeline.py
----------------
Everything that touches data before it reaches the model.

Column resolution (three tiers, applied in order for each missing column):
  Tier 1 – direct match: column exists in CSV as-is
  Tier 2 – alias:        a known alias for the canonical name exists in CSV
  Tier 3 – auto-derive:  computed from timestamp via pandas .dt accessor

This ensures the pipeline works regardless of whether the cleaned CSV
comes from the old preprocessing script (dow_sin) or the new one
(day_of_week_sin), or is missing cyclical columns entirely.

Any column still unresolvable after all three tiers raises a hard error
with a clear diagnostic message.

Split: strict chronological — NO shuffle at any point.
Normalisation: StandardScaler fitted on train split only.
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
        self._check()
        n, s, f = X.shape
        return self.scaler_X.transform(X.reshape(-1, f)).reshape(n, s, f)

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

    def __init__(self, config: dict):
        d = config["data"]
        self.dataset_path  = config["paths"]["dataset"]
        self.ts_col        = d["timestamp_column"]
        self.target_col    = d["target_column"]
        self.feature_cols  = list(d["feature_columns"])
        self.seq_len       = d["sequence_length"]
        self.test_size     = d["test_size"]
        self.val_size      = d["val_size"]
        self.batch_size    = config["training"]["batch_size"]
        self.aliases       = d.get("column_aliases", {})
        self.auto_derive   = d.get("auto_derive", {}).get("cyclical_map", {})

        self.normalizer:   Normalizer = Normalizer()
        self.n_features:   int        = 0
        self.split_sizes:  dict       = {}
        self.target_stats: dict       = {}

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def build(self) -> tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader]:
        print("[DataPipeline] Starting data pipeline...")

        df               = self._load()
        df               = self._resolve_columns(df)
        features, target = self._select(df)
        X, y             = self._make_sequences(features, target)
        splits           = self._split(X, y)
        splits           = self._normalize(*splits)
        loaders          = self._make_loaders(*splits)

        print(f"""
[DataPipeline] Pipeline complete
  Features    : {self.n_features}
  Seq length  : {self.seq_len}
  Train       : {self.split_sizes['train']:,}
  Validation  : {self.split_sizes['val']:,}
  Test        : {self.split_sizes['test']:,}
  Target mean : {self.normalizer.target_mean:.4f}  std: {self.normalizer.target_std:.4f}
""")
        return loaders

    # ------------------------------------------------------------------
    # Column resolution
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if not missing:
            print("[DataPipeline] All feature columns present in CSV")
            return df

        print(f"[DataPipeline] Resolving {len(missing)} missing columns: {missing}")
        alias_log   = []
        derived_log = []

        for col in missing:

            # ── Tier 2: alias ──────────────────────────────────────────
            for alias in self.aliases.get(col, []):
                if alias in df.columns:
                    df[col] = df[alias]
                    alias_log.append(f"'{alias}' → '{col}'")
                    break

            if col in df.columns:
                continue

            # ── Tier 3: derive from timestamp ──────────────────────────
            if col in self.auto_derive:
                p        = self.auto_derive[col]
                accessor = p["accessor"]
                period   = p["period"]
                use_cos  = p.get("component", "sin") == "cos"
                try:
                    vals    = getattr(df[self.ts_col].dt, accessor).values.astype(float)
                    angle   = 2 * np.pi * vals / period
                    df[col] = np.cos(angle) if use_cos else np.sin(angle)
                    derived_log.append(col)
                except AttributeError:
                    pass  # will be caught by the final check below

        if alias_log:
            print(f"[DataPipeline] Alias resolved  : {alias_log}")
        if derived_log:
            print(f"[DataPipeline] Auto-derived    : {derived_log}")

        still_missing = [c for c in self.feature_cols if c not in df.columns]
        if still_missing:
            raise ValueError(
                f"[DataPipeline] UNRESOLVABLE: {still_missing}\n"
                f"CSV has: {df.columns.tolist()}\n"
                f"Add to column_aliases or auto_derive in config."
            )

        return df

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        print(f"[DataPipeline] Loading: {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        df[self.ts_col] = pd.to_datetime(df[self.ts_col])
        df = df.sort_values(self.ts_col).reset_index(drop=True)
        print(f"[DataPipeline] Loaded {len(df):,} rows | "
              f"{df[self.ts_col].min()} → {df[self.ts_col].max()}")
        print(f"[DataPipeline] CSV columns: {df.columns.tolist()}")
        return df

    def _select(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        print(f"[DataPipeline] Features ({len(self.feature_cols)}): {self.feature_cols}")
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

    def _make_sequences(
        self, features: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sliding window via NumPy stride tricks — no Python loop, ~10× faster.

            X[i] = features[i : i+seq_len]   [seq_len, n_features]
            y[i] = target[i+seq_len]           scalar
        """
        print(f"[DataPipeline] Building sequences (window={self.seq_len})...")
        n, f  = features.shape
        n_seq = n - self.seq_len
        row, item = features.strides

        X = np.lib.stride_tricks.as_strided(
            features,
            shape  = (n_seq, self.seq_len, f),
            strides= (row, row, item),
        ).copy()
        y = target[self.seq_len : n_seq + self.seq_len]

        print(f"[DataPipeline] Sequences: X={X.shape}  y={y.shape}")
        return X, y

    def _split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """
        Strict chronological split — NO shuffle at any stage.
        Shuffling a time series allows future data into training (leakage).

            |──── train (70%) ────|── val (15%) ──|── test (15%) ──|
        """
        n       = len(y)
        n_test  = int(n * self.test_size)
        n_val   = int(n * self.val_size)
        n_train = n - n_test - n_val

        X_tr, y_tr = X[:n_train],                    y[:n_train]
        X_va, y_va = X[n_train:n_train+n_val],       y[n_train:n_train+n_val]
        X_te, y_te = X[n_train+n_val:],              y[n_train+n_val:]

        self.split_sizes = {"train": n_train, "val": n_val, "test": len(y_te)}
        print(f"[DataPipeline] Split → train={n_train:,}  val={n_val:,}  test={len(y_te):,}")
        return X_tr, X_va, X_te, y_tr, y_va, y_te

    def _normalize(
        self, X_tr, X_va, X_te, y_tr, y_va, y_te
    ) -> tuple[np.ndarray, ...]:
        """Fit on training split only — prevents val/test leakage."""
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

    def _make_loaders(
        self, X_tr, X_va, X_te, y_tr, y_va, y_te
    ) -> tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader]:
        kw = dict(num_workers=0, pin_memory=True)
        return (
            TorchDataLoader(PowerDataset(X_tr, y_tr), batch_size=self.batch_size, shuffle=True,  **kw),
            TorchDataLoader(PowerDataset(X_va, y_va), batch_size=self.batch_size, shuffle=False, **kw),
            TorchDataLoader(PowerDataset(X_te, y_te), batch_size=self.batch_size, shuffle=False, **kw),
        )