"""
visualizer.py
-------------
TrainingVisualizer: produces diagnostic plots for the training run.

Panel 1 – loss_curve.png  (2 panels)
    Left  : Train vs Validation MSE over epochs
    Right : Learning rate schedule over epochs

Panel 2 – predictions.png  (2 panels)
    Left  : Predicted vs Actual power (first N test samples, time series)
    Right : Scatter plot — predicted vs actual (full test set)

Config keys used:
    paths.output_dir
    outputs.loss_plot_filename
    outputs.prediction_plot_filename
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


class TrainingVisualizer:

    def __init__(self, config: dict):
        self.output_dir     = config["paths"]["output_dir"]
        self.loss_filename  = config["outputs"]["loss_plot_filename"]
        self.pred_filename  = config["outputs"]["prediction_plot_filename"]
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def plot_loss_curve(self, history: dict) -> str:
        """
        history: dict with keys train_loss, val_loss, lr_history, best_epoch
        """
        print("[Visualizer] Plotting loss curves...")

        train = history["train_loss"]
        val   = history["val_loss"]
        lrs   = history["lr_history"]
        best  = history["best_epoch"]
        epochs = list(range(1, len(train) + 1))

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Training Diagnostics", fontsize=14, fontweight="bold")

        # ── Loss curves ───────────────────────────────────────────────
        ax = axes[0]
        ax.plot(epochs, train, label="Train MSE",      color="#1976d2", linewidth=1.5)
        ax.plot(epochs, val,   label="Validation MSE", color="#e53935", linewidth=1.5)
        if best and best <= len(epochs):
            ax.axvline(best, color="#43a047", linestyle="--", linewidth=1,
                       label=f"Best epoch ({best})")
            ax.scatter([best], [val[best - 1]], color="#43a047", zorder=5, s=60)
        ax.set_title("Loss (MSE) over Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (normalised scale)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1, len(epochs))

        # ── Learning rate ─────────────────────────────────────────────
        ax = axes[1]
        ax.plot(epochs, lrs, color="#f57c00", linewidth=1.5)
        ax.set_title("Learning Rate Schedule")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3, which="both")
        ax.set_xlim(1, len(epochs))

        plt.tight_layout()
        path = os.path.join(self.output_dir, self.loss_filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Loss curve saved → {path}")
        return path

    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_samples: int = 500,
    ) -> str:
        """
        y_true, y_pred: arrays in original scale (W).
        n_samples: number of test samples shown in the time series panel.
        """
        print("[Visualizer] Plotting predictions...")

        n = min(n_samples, len(y_true))
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        fig.suptitle("Test Set Predictions vs Actual", fontsize=14, fontweight="bold")

        # ── Time series ───────────────────────────────────────────────
        ax = axes[0]
        ax.plot(y_true[:n], label="Actual",    color="#1976d2", linewidth=0.8, alpha=0.85)
        ax.plot(y_pred[:n], label="Predicted", color="#e53935", linewidth=0.8, alpha=0.85)
        ax.set_title(f"First {n} Test Samples")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("Zone 1 Power (W)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # ── Scatter ───────────────────────────────────────────────────
        ax = axes[1]
        ax.scatter(y_true, y_pred, alpha=0.15, s=4, color="#1976d2")
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="Perfect fit")

        # Error bands ±5%
        ax.fill_between([lo, hi], [lo * 0.95, hi * 0.95],
                        [lo * 1.05, hi * 1.05],
                        alpha=0.08, color="#43a047", label="±5% band")

        ax.set_title("Predicted vs Actual (full test set)")
        ax.set_xlabel("Actual (W)")
        ax.set_ylabel("Predicted (W)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, self.pred_filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Prediction plot saved → {path}")
        return path