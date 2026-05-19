"""
evaluator.py
------------
Evaluator: runs inference on the test set and computes regression metrics.

Metrics reported:
    MSE   – Mean Squared Error (in normalised space)
    RMSE  – Root Mean Squared Error (original scale, W)
    MAE   – Mean Absolute Error (original scale, W)
    MAPE  – Mean Absolute Percentage Error (%)
    R²    – Coefficient of determination

Public interface:
    evaluator = Evaluator(model, normalizer, config, device)
    metrics   = evaluator.evaluate(test_loader)

    After evaluate():
        evaluator.y_true   – np.ndarray, original scale
        evaluator.y_pred   – np.ndarray, original scale

Config keys used:
    paths.output_dir
"""

import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_pipeline import Normalizer


class Evaluator:
    """
    Args:
        model      : trained LSTMPowerModel (weights already loaded)
        normalizer : fitted Normalizer from DataPipeline
        config     : full config dict
        device     : torch.device
    """

    def __init__(
        self,
        model:      nn.Module,
        normalizer: Normalizer,
        config:     dict,
        device:     torch.device,
    ):
        self.model      = model
        self.normalizer = normalizer
        self.device     = device
        self.output_dir = config["paths"]["output_dir"]

        # Populated after evaluate()
        self.y_true: np.ndarray = np.array([])
        self.y_pred: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def evaluate(self, test_loader: DataLoader) -> dict:
        """
        Run full inference on test_loader, compute metrics, print report.

        Returns:
            dict with keys: mse, rmse, mae, mape, r2
        """
        print("[Evaluator] Running inference on test set...")

        y_pred_scaled, y_true_scaled = self._predict(test_loader)

        # Back to original scale
        self.y_pred = self.normalizer.inverse_transform_y(y_pred_scaled)
        self.y_true = self.normalizer.inverse_transform_y(y_true_scaled)

        metrics = self._compute_metrics(self.y_true, self.y_pred)
        self._print_report(metrics)

        return metrics

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _predict(
        self, loader: DataLoader
    ) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        preds_list = []
        truth_list = []

        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                out = self.model(batch_X).squeeze().cpu().numpy()
                preds_list.append(out if out.ndim > 0 else out.reshape(1))
                truth_list.append(batch_y.numpy())

        y_pred = np.concatenate(preds_list)
        y_true = np.concatenate(truth_list)
        print(f"[Evaluator] Predictions collected: {len(y_pred):,} samples")
        return y_pred, y_true

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        mse  = float(np.mean((y_true - y_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae  = float(np.mean(np.abs(y_true - y_pred)))

        # MAPE – guard against division by zero
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

        # R²
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2     = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")

        return {"mse": mse, "rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

    @staticmethod
    def _print_report(metrics: dict) -> None:
        print(f"""
Test Set Evaluation
─────────────────────────────────────
  MSE   : {metrics['mse']:.4f}  W²
  RMSE  : {metrics['rmse']:.4f}  W       (original scale)
  MAE   : {metrics['mae']:.4f}  W       (original scale)
  MAPE  : {metrics['mape']:.2f} %
  R²    : {metrics['r2']:.4f}
─────────────────────────────────────
""")