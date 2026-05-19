"""
exporter.py
-----------
TrainingExporter: persists all artefacts needed after training.

Artefacts saved:
  norm_features_mean.txt    – feature scaler means   (for SystemC inference)
  norm_features_std.txt     – feature scaler stds    (for SystemC inference)
  norm_target_params.txt    – [target_mean, target_std]
  training_log.csv          – per-epoch train_loss, val_loss, lr
  training_report.txt       – human-readable summary of the full run

Config keys used:
    paths.output_dir
    outputs.*
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from data_pipeline import Normalizer


class TrainingExporter:

    def __init__(self, config: dict):
        self.output_dir  = config["paths"]["output_dir"]
        self.out         = config["outputs"]
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def export_all(
        self,
        normalizer: Normalizer,
        history:    dict,
        metrics:    dict,
        config:     dict,
    ) -> dict:
        print("[Exporter] Saving training artefacts...")

        paths = {}
        paths["norm_mean"]    = self._save_norm_mean(normalizer)
        paths["norm_std"]     = self._save_norm_std(normalizer)
        paths["norm_target"]  = self._save_norm_target(normalizer)
        paths["training_log"] = self._save_training_log(history)
        paths["report"]       = self._save_report(history, metrics, config)

        print("[Exporter] All artefacts saved:")
        for label, p in paths.items():
            print(f"  {label:<18} → {p}")
        return paths

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _save_norm_mean(self, normalizer: Normalizer) -> str:
        path = os.path.join(self.output_dir, self.out["norm_features_mean"])
        np.savetxt(path, normalizer.feature_mean)
        return path

    def _save_norm_std(self, normalizer: Normalizer) -> str:
        path = os.path.join(self.output_dir, self.out["norm_features_std"])
        np.savetxt(path, normalizer.feature_std)
        return path

    def _save_norm_target(self, normalizer: Normalizer) -> str:
        path = os.path.join(self.output_dir, self.out["norm_target_params"])
        np.savetxt(path, np.array([normalizer.target_mean, normalizer.target_std]))
        return path

    def _save_training_log(self, history: dict) -> str:
        log = pd.DataFrame({
            "epoch":      list(range(1, len(history["train_loss"]) + 1)),
            "train_loss": history["train_loss"],
            "val_loss":   history["val_loss"],
            "lr":         history["lr_history"],
        })
        path = os.path.join(self.output_dir, self.out["training_log_filename"])
        log.to_csv(path, index=False)
        return path

    def _save_report(self, history: dict, metrics: dict, config: dict) -> str:
        d  = config["data"]
        m  = config["model"]
        t  = config["training"]

        lines = [
            "=" * 70,
            "LSTM POWER FORECASTING — TRAINING REPORT",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
            "DATASET",
            "-" * 40,
            f"  Path              : {config['paths']['dataset']}",
            f"  Target            : {d['target_column']}",
            f"  Features          : {d['feature_columns']}",
            f"  Sequence length   : {d['sequence_length']} timesteps",
            f"  Split (train/val/test): {int((1-d['test_size']-d['val_size'])*100)}/"
            f"{int(d['val_size']*100)}/{int(d['test_size']*100)} %",
            "",
            "MODEL",
            "-" * 40,
            f"  Architecture  : {'Bi' if m['bidirectional'] else ''}LSTM",
            f"  Hidden size   : {m['hidden_size']}",
            f"  Layers        : {m['num_layers']}",
            f"  Dropout       : {m['dropout']}",
            "",
            "TRAINING",
            "-" * 40,
            f"  Max epochs    : {t['epochs']}",
            f"  Batch size    : {t['batch_size']}",
            f"  LR (initial)  : {t['learning_rate']}",
            f"  Weight decay  : {t['weight_decay']}",
            f"  Grad clip     : {t['grad_clip_norm']}",
            f"  Early stop    : patience={t['early_stopping_patience']}",
            f"  Epochs run    : {len(history['train_loss'])}",
            f"  Best epoch    : {history['best_epoch']}",
            f"  Best val MSE  : {history['best_val_loss']:.6f}",
            "",
            "TEST SET METRICS  (original scale)",
            "-" * 40,
            f"  RMSE  : {metrics['rmse']:.4f} W",
            f"  MAE   : {metrics['mae']:.4f} W",
            f"  MAPE  : {metrics['mape']:.2f} %",
            f"  R²    : {metrics['r2']:.4f}",
            "",
            "=" * 70,
        ]

        path = os.path.join(self.output_dir, self.out["report_filename"])
        with open(path, "w") as f:
            f.write("\n".join(lines))
        return path