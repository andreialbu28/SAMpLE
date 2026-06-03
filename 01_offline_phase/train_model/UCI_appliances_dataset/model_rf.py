"""
model_rf.py
-----------
Random Forest power forecaster implementing BaseModel.

Differences from the original train_rf.py
──────────────────────────────────────────
• Integrates into the shared pipeline (DataPipeline, Evaluator, Exporter,
  Visualizer) instead of being a standalone script.
• Uses the SAME DataPipeline split (chronological 70/15/15%) for consistency
  with LSTM results.  The original train_rf.py used a stratified temporal
  split (every-7th-row test) which gave different train/test distributions
  than the LSTM — making model comparisons meaningless.
• ONNX export lives here rather than in a separate script.
• Feature columns come from config, not from a hardcoded list.
• zone2_power / zone3_power are EXCLUDED from RF features by default
  because they are not available at inference time in the C++ simulator
  (data leakage).  Controlled by config["model"]["rf_exclude_cols"].

Config keys used (from config["model"]):
    type                : "rf"
    n_estimators        : int   (default 150)
    max_depth           : int   (default 10)
    min_samples_leaf    : int   (default 15)
    max_features        : str   (default "sqrt")
    rf_exclude_cols     : list  (columns to drop from features before fitting)

Config keys used (from config["outputs"]):
    best_model_filename     (used as .pkl path)
    norm_features_mean/std  (same files as LSTM — same scaler format)
    norm_target_params
    report_filename

Outputs (in addition to shared outputs):
    rf_model.onnx           ONNX graph (for C++ ORT inference)
    rf_metrics.txt          sklearn vs ORT evaluation report
    rf_feature_importance.png
"""

import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

from base_model import BaseModel


class RFPowerModel(BaseModel):

    def __init__(
        self,
        n_features:       int,
        n_estimators:     int   = 150,
        max_depth:        int   = 10,
        min_samples_leaf: int   = 15,
        max_features:     str   = "sqrt",
        random_state:     int   = 42,
        exclude_cols:     list  = None,
        feature_names:    list  = None,
        output_dir:       str   = "./training_output",
    ):
        self.n_features       = n_features
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features     = max_features
        self.random_state     = random_state
        self.exclude_cols     = exclude_cols or []
        self.feature_names    = feature_names or []
        self.output_dir       = output_dir

        self._rf   = None     # set after fit()
        self._onnx = None     # set after export_onnx()

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
        """
        X_train/X_val: [N, n_features]  normalised
        y_train/y_val: [N]              normalised

        Returns history dict (compatible with TrainingVisualizer —
        RF has no per-epoch losses, so we return a single-point history).
        """
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_squared_error

        print(f"[RF] Training with params:")
        print(f"  n_estimators     = {self.n_estimators}")
        print(f"  max_depth        = {self.max_depth}")
        print(f"  min_samples_leaf = {self.min_samples_leaf}")
        print(f"  max_features     = {self.max_features}")
        print(f"  n_features       = {X_train.shape[1]}  (after exclusions)")

        self._rf = RandomForestRegressor(
            n_estimators     = self.n_estimators,
            max_depth        = self.max_depth,
            min_samples_leaf = self.min_samples_leaf,
            max_features     = self.max_features,
            random_state     = self.random_state,
            n_jobs           = -1,
            verbose          = 0,
        )

        t0 = time.time()
        self._rf.fit(X_train, y_train)
        elapsed = time.time() - t0

        train_loss = float(mean_squared_error(y_train, self._rf.predict(X_train)))
        val_loss   = float(mean_squared_error(y_val,   self._rf.predict(X_val)))

        print(f"[RF] Training done in {elapsed:.1f} s")
        print(f"[RF] Train MSE (normalised): {train_loss:.6f}")
        print(f"[RF] Val   MSE (normalised): {val_loss:.6f}")

        self._print_feature_importance()

        # RF has no epochs — return a single-entry history so downstream
        # classes (Exporter, Visualizer) get a compatible structure.
        return {
            "train_loss":    [train_loss],
            "val_loss":      [val_loss],
            "lr_history":    [0.0],
            "best_epoch":    1,
            "best_val_loss": val_loss,
            "training_time_s": elapsed,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: [N, n_features] normalised → [N] normalised predictions."""
        self._check_fitted()
        return self._rf.predict(X)

    def save(self, path: str) -> None:
        """Save as pickle (RF cannot be saved as a single .pt file)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Use .pkl extension — replace .pt suffix if needed
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump({
                "model":         self._rf,
                "feature_names": self.feature_names,
                "n_features":    self.n_features,
            }, f)
        print(f"[RF] Model saved → {pkl_path}")

    def load(self, path: str) -> None:
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        self._rf          = data["model"]
        self.feature_names = data.get("feature_names", self.feature_names)
        print(f"[RF] Model loaded from {pkl_path}")

    def summary(self) -> None:
        n_trees = self._rf.n_estimators if self._rf else self.n_estimators
        print(f"""
Model Summary  [Random Forest]
─────────────────────────────────────
  Trees             : {n_trees}
  Max depth         : {self.max_depth}
  Min samples/leaf  : {self.min_samples_leaf}
  Max features      : {self.max_features}
  N features        : {self.n_features}
  Excluded cols     : {self.exclude_cols}
─────────────────────────────────────
""")

    @classmethod
    def from_config(cls, config: dict, n_features: int) -> "RFPowerModel":
        m = config["model"]
        return cls(
            n_features       = n_features,
            n_estimators     = m.get("n_estimators",     150),
            max_depth        = m.get("max_depth",        10),
            min_samples_leaf = m.get("min_samples_leaf", 15),
            max_features     = m.get("max_features",     "sqrt"),
            random_state     = m.get("random_state",     42),
            exclude_cols     = m.get("rf_exclude_cols",  []),
            feature_names    = config["data"].get("feature_columns", []),
            output_dir       = config["paths"]["output_dir"],
        )

    # ------------------------------------------------------------------
    # ONNX export
    # ------------------------------------------------------------------

    def export_onnx(self, n_features_actual: int) -> str:
        """
        Export the trained RF to ONNX format for C++ ORT inference.

        Returns the path of the saved .onnx file.
        """
        self._check_fitted()
        try:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType
        except ImportError:
            print("[RF] ⚠ skl2onnx not installed — skipping ONNX export.")
            print("    pip install skl2onnx")
            return ""

        print("[RF] Exporting to ONNX (opset 13)...")
        initial_type = [("float_input", FloatTensorType([None, n_features_actual]))]
        onnx_model   = convert_sklearn(self._rf, initial_types=initial_type, target_opset=13)

        onnx_path = os.path.join(self.output_dir, "rf_model.onnx")
        Path(onnx_path).write_bytes(onnx_model.SerializeToString())
        print(f"[RF] ONNX model saved → {onnx_path}")

        self._validate_onnx(onnx_path, n_features_actual)
        return onnx_path

    def _validate_onnx(self, onnx_path: str, n_features: int) -> None:
        """Run a quick sanity check with ONNX Runtime."""
        try:
            import onnxruntime as ort
        except ImportError:
            print("[RF] ⚠ onnxruntime not installed — skipping ORT validation.")
            return

        sess   = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        iname  = sess.get_inputs()[0].name
        X_fake = np.random.randn(4, n_features).astype(np.float32)
        sk_out = self._rf.predict(X_fake.astype(np.float64))
        ort_out= sess.run(None, {iname: X_fake})[0].ravel()
        delta  = np.max(np.abs(sk_out - ort_out))
        if delta > 1.0:
            print(f"[RF] ⚠ ORT vs sklearn max |Δ| = {delta:.4f} — check export.")
        else:
            print(f"[RF] ✓ ORT matches sklearn (max |Δ| = {delta:.5f})")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self._rf is None:
            raise RuntimeError("RFPowerModel: call fit() before predict() or save().")

    def _print_feature_importance(self):
        if not self.feature_names or self._rf is None:
            return
        pairs = sorted(
            zip(self.feature_names, self._rf.feature_importances_),
            key=lambda x: -x[1],
        )
        print("[RF] Feature importance:")
        for name, imp in pairs:
            bar = "█" * int(imp * 40)
            print(f"  {name:<20} {imp:.4f}  {bar}")