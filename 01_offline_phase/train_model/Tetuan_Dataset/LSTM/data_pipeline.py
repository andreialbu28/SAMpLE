"""
data_pipeline.py
----------------
Everything that touches data before it reaches the model:

  DataPipeline   – top-level façade; call .build() to get DataLoaders
  ├── _load()         – reads the CSV, parses timestamps
  ├── _select()       – picks feature / target columns, logs missing ones
  ├── _make_sequences() – sliding-window sequence builder
  ├── _normalize()    – StandardScaler for features and target (fits on train)
  ├── _split()        – chronological train / val / test split
  └── _make_loaders() – wraps numpy arrays into PyTorch DataLoaders

  PowerDataset   – thin torch.utils.data.Dataset wrapper
  Normalizer     – holds fitted scalers; exposes inverse_transform for targets

Config keys used:
    paths.dataset
    data.timestamp_column
    data.target_column
    data.feature_columns
    data.sequence_length
    data.test_size
    data.val_size
    data.random_seed
    training.batch_size
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
# PowerDataset
# ─────────────────────────────────────────────────────────────────────────────

class PowerDataset(Dataset):
    """
    Thin wrapper that converts numpy arrays to FloatTensors.

    Args:
        features : np.ndarray  shape [N, seq_len, n_features]
        targets  : np.ndarray  shape [N]
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.X = torch.FloatTensor(features)
        self.y = torch.FloatTensor(targets)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Normalizer
# ─────────────────────────────────────────────────────────────────────────────

class Normalizer:
    """
    Holds two fitted StandardScalers: one for features, one for the target.
    Call fit() once on training data; transform() / inverse_transform() afterwards.
    """

    def __init__(self):
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting (call once, on training split only)
    # ------------------------------------------------------------------

    def fit(self, X_flat: np.ndarray, y_train: np.ndarray) -> None:
        """
        X_flat : [N_train * seq_len, n_features]  (pre-flattened)
        y_train: [N_train]
        """
        self.scaler_X.fit(X_flat)
        self.scaler_y.fit(y_train.reshape(-1, 1))
        self._fitted = True

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        """X : [N, seq_len, n_features] → same shape, normalised."""
        self._check_fitted()
        n, s, f = X.shape
        return self.scaler_X.transform(X.reshape(-1, f)).reshape(n, s, f)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        """y : [N] → [N], z-scored."""
        self._check_fitted()
        return self.scaler_y.transform(y.reshape(-1, 1)).flatten()

    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        """y_scaled : [N] → [N], original scale."""
        self._check_fitted()
        return self.scaler_y.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).flatten()

    # ------------------------------------------------------------------
    # Persistence helpers (called by DataPipeline)
    # ------------------------------------------------------------------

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

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Normalizer.fit() must be called before transform().")


# ─────────────────────────────────────────────────────────────────────────────
# DataPipeline
# ─────────────────────────────────────────────────────────────────────────────

class DataPipeline:
    """
    Orchestrates the full data pipeline from CSV to PyTorch DataLoaders.

    Usage:
        pipeline = DataPipeline(config)
        train_loader, val_loader, test_loader = pipeline.build()

        # After build():
        pipeline.normalizer      – fitted Normalizer (for inference)
        pipeline.n_features      – int (model input_size)
        pipeline.split_sizes     – dict {"train": N, "val": N, "test": N}
        pipeline.target_stats    – dict {"min", "mean", "max"}
    """

    def __init__(self, config: dict):
        d = config["data"]
        self.dataset_path    = config["paths"]["dataset"]
        self.ts_col          = d["timestamp_column"]
        self.target_col      = d["target_column"]
        self.feature_cols    = d["feature_columns"]
        self.seq_len         = d["sequence_length"]
        self.test_size       = d["test_size"]
        self.val_size        = d["val_size"]
        self.seed            = d["random_seed"]
        self.batch_size      = config["training"]["batch_size"]

        # Populated by build()
        self.normalizer: Normalizer = Normalizer()
        self.n_features: int        = 0
        self.split_sizes: dict      = {}
        self.target_stats: dict     = {}

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def build(self) -> tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader]:
        """Run full pipeline and return (train_loader, val_loader, test_loader)."""
        print("[DataPipeline] Starting data pipeline...")

        df               = self._load()
        features, target = self._select(df)
        X, y             = self._make_sequences(features, target)
        X_tr, X_va, X_te, y_tr, y_va, y_te = self._split(X, y)
        X_tr, X_va, X_te, y_tr, y_va, y_te = self._normalize(
            X_tr, X_va, X_te, y_tr, y_va, y_te
        )
        loaders = self._make_loaders(X_tr, X_va, X_te, y_tr, y_va, y_te)

        print(f"""
[DataPipeline] Pipeline complete
  Features    : {self.n_features}
  Seq length  : {self.seq_len}
  Train       : {self.split_sizes['train']:,} samples
  Validation  : {self.split_sizes['val']:,} samples
  Test        : {self.split_sizes['test']:,} samples
  Target mean : {self.normalizer.target_mean:.4f}  std: {self.normalizer.target_std:.4f}
""")
        return loaders

    # ------------------------------------------------------------------
    # Private stages
    # ------------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        print(f"[DataPipeline] Loading: {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        df[self.ts_col] = pd.to_datetime(df[self.ts_col])
        df = df.sort_values(self.ts_col).reset_index(drop=True)
        print(f"[DataPipeline] Loaded {len(df):,} rows | "
              f"{df[self.ts_col].min()} → {df[self.ts_col].max()}")
        return df

    def _select(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        available = [c for c in self.feature_cols if c in df.columns]
        missing   = [c for c in self.feature_cols if c not in df.columns]

        if missing:
            print(f"[DataPipeline] ⚠ Missing feature columns: {missing}")
        print(f"[DataPipeline] Features selected ({len(available)}): {available}")

        self.n_features = len(available)
        self.feature_cols = available   # update to only available ones

        target = df[self.target_col].values
        self.target_stats = {
            "min":  float(target.min()),
            "mean": float(target.mean()),
            "max":  float(target.max()),
        }
        print(f"[DataPipeline] Target '{self.target_col}': "
              f"min={self.target_stats['min']:.2f}  "
              f"mean={self.target_stats['mean']:.2f}  "
              f"max={self.target_stats['max']:.2f}")

        return df[available].values, target

    def _make_sequences(
        self, features: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build sliding-window sequences.

        For sample i:
            X[i] = features[i : i+seq_len]          shape [seq_len, n_features]
            y[i] = target[i+seq_len]                 scalar
        """
        print(f"[DataPipeline] Building sequences (window={self.seq_len})...")
        n = len(features) - self.seq_len - 1
        X = np.stack([features[i : i + self.seq_len]     for i in range(n)])
        y = np.array( [target[i + self.seq_len]           for i in range(n)])
        print(f"[DataPipeline] Sequences: X={X.shape}  y={y.shape}")
        return X, y

    def _split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """
        Chronological (non-shuffled) split to preserve temporal order.

            |──── train ────|── val ──|── test ──|
        """
        n = len(y)
        n_test  = int(n * self.test_size)
        n_val   = int(n * self.val_size)
        n_train = n - n_test - n_val

        X_tr = X[:n_train];          y_tr = y[:n_train]
        X_va = X[n_train:n_train+n_val]; y_va = y[n_train:n_train+n_val]
        X_te = X[n_train+n_val:];    y_te = y[n_train+n_val:]

        self.split_sizes = {"train": n_train, "val": n_val, "test": len(y_te)}
        print(f"[DataPipeline] Split → train={n_train:,}  val={n_val:,}  test={len(y_te):,}")
        return X_tr, X_va, X_te, y_tr, y_va, y_te

    def _normalize(
        self,
        X_tr, X_va, X_te,
        y_tr, y_va, y_te,
    ) -> tuple[np.ndarray, ...]:
        """Fit on train only; transform all splits."""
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
        self,
        X_tr, X_va, X_te,
        y_tr, y_va, y_te,
    ) -> tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader]:
        train_loader = TorchDataLoader(
            PowerDataset(X_tr, y_tr),
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=0,
        )
        val_loader = TorchDataLoader(
            PowerDataset(X_va, y_va),
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=0,
        )
        test_loader = TorchDataLoader(
            PowerDataset(X_te, y_te),
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=0,
        )
        print("[DataPipeline] DataLoaders ready")
        return train_loader, val_loader, test_loader