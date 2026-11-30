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
  feature_names.txt         – input column order expected by the C++ side
  sim_config.json           – ready-to-run config for sample_sim (C++)

_model_section() / _training_section() are the only places that need
a branch when a new model type is added; everything else is generic.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from .data_pipeline import Normalizer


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
        X_test:     np.ndarray = None,
        y_test:     np.ndarray = None,
    ) -> dict:
        print("[Exporter] Saving training artefacts...")
        paths = {}
        paths["norm_mean"]     = self._save_norm_mean(normalizer, config)
        paths["norm_std"]      = self._save_norm_std(normalizer, config)
        paths["norm_target"]   = self._save_norm_target(normalizer)
        paths["feature_names"] = self._save_feature_names(config)
        if X_test is not None and y_test is not None:
            paths["test_set"] = self._save_test_set(
                X_test, y_test, normalizer, config)
        paths["training_log"]  = self._save_training_log(history)
        paths["report"]        = self._save_report(history, metrics, config)
        paths["sim_config"]    = self._save_sim_config(normalizer, metrics, config)
        print("[Exporter] All artefacts saved:")
        for label, p in paths.items():
            print(f"  {label:<18} → {p}")
        return paths

    # ------------------------------------------------------------------
    # Norm files
    # ------------------------------------------------------------------

    def _save_test_set(self,
                       X_test: np.ndarray,
                       y_test: np.ndarray,
                       normalizer,
                       config: dict) -> str:
        """
        Save the denormalised test set as test_set.csv for the C++ testbench.
        Columns: all feature columns (in flat order) + target column.
        Both X and y are inverse-transformed to original scale.

        For flattened-window models X_test has shape [N, seq_len*F].
        The CSV header uses flat_feature_names if available, else feature_columns.
        """
        feature_cols = config.get("data", {}).get("feature_columns", [])
        target_col   = config["data"]["target_column"]

        # Inverse-transform features (undo StandardScaler)
        # feature_mean/std in the normalizer match the tiled params
        mean = np.repeat(normalizer.feature_mean,
                         X_test.shape[1] // len(normalizer.feature_mean))                if X_test.shape[1] != len(normalizer.feature_mean)                else normalizer.feature_mean
        std  = np.repeat(normalizer.feature_std,
                         X_test.shape[1] // len(normalizer.feature_std))                if X_test.shape[1] != len(normalizer.feature_std)                else normalizer.feature_std

        X_raw = X_test * std + mean
        y_raw = normalizer.inverse_transform_y(y_test)

        import pandas as pd
        df = pd.DataFrame(X_raw, columns=feature_cols)
        df[target_col] = y_raw

        path = os.path.join(self.output_dir, "test_set.csv")
        df.to_csv(path, index=False)
        print(f"[Exporter] Test set saved ({len(df):,} rows) → {path}")
        return path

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

    def _save_norm_mean(self, normalizer: Normalizer, config: dict) -> str:
        """
        Save feature normalisation means.
        For sklearn models with rf_flatten_window=True, the norm params are
        tiled to match the flat feature count [seq_len * n_features].
        Layout is feature-major (matches DataPipeline._flatten_window):
          feat0_lag(S-1)...feat0_lag0, feat1_lag(S-1)...feat1_lag0, ...
        so each base feature's mean is repeated seq_len times.
        """
        mean = self._tile_norm_params(normalizer.feature_mean, config)
        path = os.path.join(self.output_dir, self.out["norm_features_mean"])
        np.savetxt(path, mean)
        return path

    def _save_norm_std(self, normalizer: Normalizer, config: dict) -> str:
        """Same tiling as _save_norm_mean for standard deviations."""
        std = self._tile_norm_params(normalizer.feature_std, config)
        path = os.path.join(self.output_dir, self.out["norm_features_std"])
        np.savetxt(path, std)
        return path

    def _tile_norm_params(self, params: np.ndarray, config: dict) -> np.ndarray:
        """
        Tile base norm params [F] → [seq_len * F] for flattened-window models.
        Each base parameter is repeated seq_len times (feature-major).
        For LSTM and non-flattened models returns params unchanged.
        """
        d = config.get("data", {})
        if not d.get("rf_flatten_window", False):
            return params
        seq_len = d.get("sequence_length", 1)
        # feature-major: tile each element seq_len times
        # np.repeat([a,b,c], 3) → [a,a,a,b,b,b,c,c,c]
        return np.repeat(params, seq_len)

    # ------------------------------------------------------------------
    # Simulation config
    # ------------------------------------------------------------------

    def _infer_period_sec(self, config: dict) -> float:
        """
        Sampling period of the dataset in seconds.

        Order of precedence: config["data"]["sample_period_sec"], then the
        median spacing of the first timestamps of the dataset CSV, then 600 s.
        """
        d = config.get("data", {})
        if "sample_period_sec" in d:
            return float(d["sample_period_sec"])
        try:
            ts_col = d.get("timestamp_column", "timestamp")
            ts = pd.read_csv(config["paths"]["dataset"], usecols=[ts_col],
                             nrows=2000, parse_dates=[ts_col])[ts_col]
            step = ts.diff().dropna().dt.total_seconds().median()
            if step and step > 0:
                return float(step)
        except Exception:
            pass
        return 600.0

    def _save_sim_config(self, normalizer: Normalizer, metrics: dict,
                         config: dict) -> str:
        """
        Write sim_config.json so the output directory is a self-contained SAMpLE
        deployment artefact (paths relative to the directory). The validation
        block only drives warnings / the `valid` port: errors above 3×RMSE and
        predictions outside mean ± 5σ of the target.
        """
        from ..artifact import write_sim_config
        mtype = config["model"]["type"].lower()
        t_mean, t_std = normalizer.target_mean, normalizer.target_std
        return str(write_sim_config(
            self.output_dir,
            target_col=config["data"]["target_column"],
            model_type=mtype,
            period_sec=self._infer_period_sec(config),
            onnx_filename=f"{mtype}_model.onnx",
            validation={
                "error_threshold": round(3.0 * float(metrics["rmse"]), 3),
                "target_min":      round(t_mean - 5.0 * t_std, 3),
                "target_max":      round(t_mean + 5.0 * t_std, 3),
            },
        ))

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