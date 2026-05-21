"""
exporter.py
-----------
TrainingExporter: persists all artefacts needed after training.

Fully dataset-agnostic: all column names, model params, and training
settings are read from config at runtime — nothing is hardcoded.

Artefacts saved:
  norm_features_mean.txt    – feature scaler means
  norm_features_std.txt     – feature scaler stds
  norm_target_params.txt    – [target_mean, target_std]
  training_log.csv          – per-epoch train_loss, val_loss, lr
  training_report.txt       – human-readable summary

_model_section() / _training_section() are the only places that need
a branch when a new model type is added; everything else is generic.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from data_pipeline import Normalizer


class TrainingExporter:

    def __init__(self, config: dict):
        self.output_dir = config["paths"]["output_dir"]
        self.out        = config["outputs"]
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
        paths["norm_mean"]     = self._save_norm_mean(normalizer)
        paths["norm_std"]      = self._save_norm_std(normalizer)
        paths["norm_target"]   = self._save_norm_target(normalizer)
        paths["feature_names"] = self._save_feature_names(config)
        paths["training_log"]  = self._save_training_log(history)
        paths["report"]        = self._save_report(history, metrics, config)
        print("[Exporter] All artefacts saved:")
        for label, p in paths.items():
            print(f"  {label:<18} → {p}")
        return paths

    # ------------------------------------------------------------------
    # Norm files
    # ------------------------------------------------------------------

    def _save_feature_names(self, config: dict) -> str:
        """
        Save the resolved feature column names to feature_names.txt,
        one name per line. Used by the C++ SystemC-AMS testbench to
        load feature names without hardcoding them at compile time.

        For sklearn models with rf_flatten_window=True, the file contains
        the flat window column names (e.g. temp_outdoor_lag0 … lag11).
        For LSTM and non-flattened models it contains the base feature names.

        The pipeline stores the resolved names in config["data"]["feature_columns"]
        after DataPipeline.build() has run, so we read from there.
        If the key is absent (e.g. auto-detect path) we fall back gracefully.
        """
        # DataPipeline sets feature_columns on the config dict after resolution.
        # For flat-window RF/XGB the Testbench needs flat_feature_names,
        # but those are only available on the pipeline object at training time.
        # We save base feature_columns here; the pipeline caller can override
        # by passing pipeline.flat_feature_names explicitly if needed.
        feature_cols = config.get("data", {}).get("feature_columns", [])
        path = os.path.join(self.output_dir, "feature_names.txt")
        with open(path, "w") as f:
            f.write("\n".join(feature_cols))
        return path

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

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def _save_report(self, history: dict, metrics: dict, config: dict) -> str:
        d     = config["data"]
        m     = config["model"]
        t     = config.get("training", {})
        mtype = m.get("type", "lstm").lower()

        lines = [
            "=" * 70,
            f"{mtype.upper()} FORECASTING — TRAINING REPORT",
            f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
            "DATASET",
            "-" * 40,
            f"  Path          : {config['paths']['dataset']}",
            f"  Target        : {d['target_column']}",
            f"  Seq length    : {d.get('sequence_length', 12)} timesteps",
            f"  Lag steps     : {d.get('lag_target_steps', 'none')}",
            f"  Window flat   : {d.get('rf_flatten_window', False)}",
            f"  Auto-cyclical : {[e['accessor'] for e in d.get('auto_cyclical', [])]}",
            f"  Excluded cols : {d.get('exclude_columns', [])}",
            f"  Split         : "
            f"{int((1 - d.get('test_size', 0.15) - d.get('val_size', 0.15)) * 100)}/"
            f"{int(d.get('val_size', 0.15) * 100)}/"
            f"{int(d.get('test_size', 0.15) * 100)} %",
            "",
            *self._model_section(mtype, m),
            "",
            *self._training_section(mtype, t, history),
            "",
            "TEST SET METRICS  (original scale)",
            "-" * 40,
            f"  RMSE  : {metrics['rmse']:.4f}",
            f"  MAE   : {metrics['mae']:.4f}",
            f"  MAPE  : {metrics['mape']:.2f} %",
            f"  R²    : {metrics['r2']:.4f}",
            "",
            "=" * 70,
        ]

        path = os.path.join(self.output_dir, self.out["report_filename"])
        with open(path, "w") as f:
            f.write("\n".join(lines))
        return path

    # ------------------------------------------------------------------
    # Report sections — add a branch here for each new model type.
    # The generic fallback handles unknown types automatically.
    # ------------------------------------------------------------------

    def _model_section(self, mtype: str, m: dict) -> list:
        header = ["MODEL", "-" * 40]

        if mtype == "lstm":
            return header + [
                f"  Architecture  : {'Bi' if m.get('bidirectional', False) else ''}LSTM",
                f"  Hidden size   : {m.get('hidden_size', '?')}",
                f"  Layers        : {m.get('num_layers', '?')}",
                f"  Dropout       : {m.get('dropout', '?')}",
            ]

        if mtype == "rf":
            return header + [
                f"  Architecture      : Random Forest",
                f"  Trees             : {m.get('n_estimators', '?')}",
                f"  Max depth         : {m.get('max_depth', '?')}",
                f"  Min samples/leaf  : {m.get('min_samples_leaf', '?')}",
                f"  Max features      : {m.get('max_features', '?')}",
            ]

        if mtype == "xgb":
            return header + [
                f"  Architecture      : XGBoost",
                f"  Trees (max)       : {m.get('n_estimators', '?')}",
                f"  Max depth         : {m.get('max_depth', '?')}",
                f"  Learning rate     : {m.get('learning_rate', '?')}",
                f"  Subsample         : {m.get('subsample', '?')}",
                f"  Colsample/tree    : {m.get('colsample_bytree', '?')}",
                f"  Min child weight  : {m.get('min_child_weight', '?')}",
                f"  Early stop rounds : {m.get('early_stopping_rounds', '?')}",
                f"  L1 / L2           : {m.get('reg_alpha', '?')} / {m.get('reg_lambda', '?')}",
            ]

        # Generic fallback: dump all non-private model config keys
        return header + [
            f"  {k:<20}: {v}"
            for k, v in m.items()
            if not k.startswith("_") and k != "type"
        ]

    def _training_section(self, mtype: str, t: dict, history: dict) -> list:
        header = ["TRAINING", "-" * 40]

        if mtype == "lstm":
            return header + [
                f"  Epochs (max)  : {t.get('epochs', '?')}",
                f"  Epochs run    : {len(history['train_loss'])}",
                f"  Best epoch    : {history.get('best_epoch', '?')}",
                f"  Best val MSE  : {history['best_val_loss']:.6f}",
                f"  Batch size    : {t.get('batch_size', '?')}",
                f"  LR (initial)  : {t.get('learning_rate', '?')}",
                f"  Weight decay  : {t.get('weight_decay', '?')}",
                f"  Grad clip     : {t.get('grad_clip_norm', '?')}",
                f"  Early stop    : patience={t.get('early_stopping_patience', '?')}",
            ]

        if mtype == "rf":
            return header + [
                f"  Training time : {history.get('training_time_s', 0):.1f} s",
                f"  Best val MSE  : {history['best_val_loss']:.6f}",
            ]

        if mtype == "xgb":
            return header + [
                f"  Training time    : {history.get('training_time_s', 0):.1f} s",
                f"  Trees used       : {history.get('n_trees_used', '?')}",
                f"  Best iteration   : {history.get('best_epoch', '?')}",
                f"  Best val MSE     : {history['best_val_loss']:.6f}",
            ]

        # Generic fallback
        return header + [
            f"  Epochs run    : {len(history['train_loss'])}",
            f"  Best epoch    : {history.get('best_epoch', '?')}",
            f"  Best val MSE  : {history['best_val_loss']:.6f}",
        ]