"""
evaluator.py
------------
Evaluator: runs inference and computes regression metrics.

Works with any BaseModel through two paths:
  LSTM path  – iterates a DataLoader, calls model.forward() via PyTorch
  Flat path  – calls model.predict(X_flat) directly (RF, ARX, etc.)

The training pipeline (pipeline.py) selects the path based on model type.

Metrics: RMSE / MAE / MAPE / R² (original scale W).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data_pipeline import Normalizer


class Evaluator:

    def __init__(self, model, normalizer: Normalizer, config: dict, device=None):
        self.model      = model
        self.normalizer = normalizer
        self.device     = device

        self.y_true: np.ndarray = np.array([])
        self.y_pred: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    # LSTM path
    # ------------------------------------------------------------------

    def evaluate(self, test_loader: DataLoader) -> dict:
        """For PyTorch nn.Module models — iterates batches via DataLoader."""
        print("[Evaluator] Inference via DataLoader (LSTM path)...")

        preds, truths = [], []
        self.model.eval()

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                out = self.model(batch_X).squeeze().cpu().numpy()
                preds.append(out if out.ndim > 0 else out.reshape(1))
                truths.append(batch_y.numpy())

        self.y_pred = self.normalizer.inverse_transform_y(np.concatenate(preds))
        self.y_true = self.normalizer.inverse_transform_y(np.concatenate(truths))
        print(f"[Evaluator] {len(self.y_pred):,} predictions")

        metrics = self._compute(self.y_true, self.y_pred)
        self._print(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Flat path (RF, ARX, …)
    # ------------------------------------------------------------------

    def evaluate_flat(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """For non-PyTorch models — calls model.predict(X) directly."""
        print("[Evaluator] Inference via flat array (sklearn path)...")

        self.y_pred = self.normalizer.inverse_transform_y(self.model.predict(X_test))
        self.y_true = self.normalizer.inverse_transform_y(y_test)
        print(f"[Evaluator] {len(self.y_pred):,} predictions")

        metrics = self._compute(self.y_true, self.y_pred)
        self._print(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Shared
    # ------------------------------------------------------------------

    @staticmethod
    def _compute(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        mse    = float(np.mean((y_true - y_pred) ** 2))
        rmse   = float(np.sqrt(mse))
        mae    = float(np.mean(np.abs(y_true - y_pred)))
        mask   = y_true != 0
        mape   = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2     = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")
        return {"mse": mse, "rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

    @staticmethod
    def _print(metrics: dict) -> None:
        print(f"""
Test Set Evaluation
─────────────────────────────────────
  RMSE  : {metrics['rmse']:.4f} W
  MAE   : {metrics['mae']:.4f} W
  MAPE  : {metrics['mape']:.2f} %
  R²    : {metrics['r2']:.4f}
─────────────────────────────────────
""")