"""
model_xgb.py
------------
XGBoost power forecaster implementing BaseModel.

Why XGBoost over Random Forest
───────────────────────────────
RF builds many independent deep trees and averages them (bagging).
XGBoost builds trees sequentially, each correcting the residuals of the
previous (boosting).  On datasets with strong autoregressive signals
(lag features dominating importance), boosting captures the residual
structure more efficiently — typically lower RMSE with fewer trees.

Key differences from model_rf.py
──────────────────────────────────
• Native early stopping: XGBoost's fit() accepts eval_set and stops
  automatically when val loss stops improving.  No separate patience
  logic needed; the history dict records the actual best iteration.
• Shallower trees: max_depth=6 is the XGBoost canonical default.
  Deep trees + boosting = overfitting; RF can afford deeper trees
  because bagging decorrelates them.
• learning_rate + n_estimators are coupled: slow LR needs more trees.
  1000 trees at lr=0.05 is a standard starting point.
• subsample / colsample_bytree add stochasticity (like RF's max_features
  and bootstrap sampling) to reduce variance.

Config keys used (from config["model"]):
    type                  : "xgb"
    n_estimators          : int   (default 1000, upper bound — early stopping applies)
    max_depth             : int   (default 6)
    learning_rate         : float (default 0.05)
    subsample             : float (default 0.8)
    colsample_bytree      : float (default 0.8)
    min_child_weight      : int   (default 10)
    early_stopping_rounds : int   (default 50)
    reg_alpha             : float (default 0.0,  L1)
    reg_lambda            : float (default 1.0,  L2)
    tree_method           : str   (default "hist")
    random_state          : int   (default 42)
    xgb_exclude_cols      : list  (columns to drop before fitting)

Outputs (in addition to shared outputs):
    xgb_model.onnx              ONNX graph for C++ ORT inference
"""

import os
import pickle
import time
from pathlib import Path

import numpy as np

from base_model import BaseModel


class XGBPowerModel(BaseModel):

    def __init__(
        self,
        n_features:            int,
        n_estimators:          int   = 1000,
        max_depth:             int   = 6,
        learning_rate:         float = 0.05,
        subsample:             float = 0.8,
        colsample_bytree:      float = 0.8,
        min_child_weight:      int   = 10,
        early_stopping_rounds: int   = 50,
        reg_alpha:             float = 0.0,
        reg_lambda:            float = 1.0,
        tree_method:           str   = "hist",
        random_state:          int   = 42,
        exclude_cols:          list  = None,
        feature_names:         list  = None,
        output_dir:            str   = "./training_output_xgb",
    ):
        self.n_features            = n_features
        self.n_estimators          = n_estimators
        self.max_depth             = max_depth
        self.learning_rate         = learning_rate
        self.subsample             = subsample
        self.colsample_bytree      = colsample_bytree
        self.min_child_weight      = min_child_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.reg_alpha             = reg_alpha
        self.reg_lambda            = reg_lambda
        self.tree_method           = tree_method
        self.random_state          = random_state
        self.exclude_cols          = exclude_cols or []
        self.feature_names         = feature_names or []
        self.output_dir            = output_dir

        self._xgb  = None   # set after fit()

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
        """
        X_train/X_val : [N, n_features]  normalised
        y_train/y_val : [N]              normalised

        Uses XGBoost native early stopping: training stops when val RMSE
        does not improve for early_stopping_rounds consecutive rounds.
        The best iteration is used automatically for predict().

        Returns a history dict compatible with TrainingExporter.
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError(
                "xgboost is not installed.\n"
                "Install with: pip install xgboost"
            )

        print(f"[XGB] Training with params:")
        print(f"  n_estimators          = {self.n_estimators}  (+ early stopping)")
        print(f"  max_depth             = {self.max_depth}")
        print(f"  learning_rate         = {self.learning_rate}")
        print(f"  subsample             = {self.subsample}")
        print(f"  colsample_bytree      = {self.colsample_bytree}")
        print(f"  min_child_weight      = {self.min_child_weight}")
        print(f"  early_stopping_rounds = {self.early_stopping_rounds}")
        print(f"  reg_alpha / lambda    = {self.reg_alpha} / {self.reg_lambda}")
        print(f"  tree_method           = {self.tree_method}")
        print(f"  n_features            = {X_train.shape[1]}  (after exclusions)")

        self._xgb = xgb.XGBRegressor(
            n_estimators          = self.n_estimators,
            max_depth             = self.max_depth,
            learning_rate         = self.learning_rate,
            subsample             = self.subsample,
            colsample_bytree      = self.colsample_bytree,
            min_child_weight      = self.min_child_weight,
            early_stopping_rounds = self.early_stopping_rounds,
            reg_alpha             = self.reg_alpha,
            reg_lambda            = self.reg_lambda,
            tree_method           = self.tree_method,
            random_state          = self.random_state,
            objective             = "reg:squarederror",
            eval_metric           = "rmse",
            verbosity             = 0,
            n_jobs                = -1,
        )

        t0 = time.time()
        self._xgb.fit(
            X_train, y_train,
            eval_set        = [(X_train, y_train), (X_val, y_val)],
            verbose         = False,
        )
        elapsed = time.time() - t0

        best_iter   = self._xgb.best_iteration
        evals       = self._xgb.evals_result()
        train_rmse  = evals["validation_0"]["rmse"]
        val_rmse    = evals["validation_1"]["rmse"]

        # Convert RMSE to MSE for consistency with RF and LSTM history format
        train_loss = [r ** 2 for r in train_rmse]
        val_loss   = [r ** 2 for r in val_rmse]

        best_val_loss = val_loss[best_iter]
        train_loss_at_best = train_loss[best_iter]

        print(f"[XGB] Training done in {elapsed:.1f} s")
        print(f"[XGB] Best iteration   : {best_iter + 1} / {len(train_loss)}")
        print(f"[XGB] Train MSE (norm) : {train_loss_at_best:.6f}")
        print(f"[XGB] Val   MSE (norm) : {best_val_loss:.6f}")

        self._print_feature_importance()

        return {
            "train_loss":      train_loss,
            "val_loss":        val_loss,
            "lr_history":      [self.learning_rate] * len(train_loss),
            "best_epoch":      best_iter + 1,      # 1-indexed for display
            "best_val_loss":   best_val_loss,
            "training_time_s": elapsed,
            "n_trees_used":    best_iter + 1,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: [N, n_features] normalised → [N] normalised predictions."""
        self._check_fitted()
        return self._xgb.predict(X)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump({
                "model":         self._xgb,
                "feature_names": self.feature_names,
                "n_features":    self.n_features,
            }, f)
        print(f"[XGB] Model saved → {pkl_path}")

    def load(self, path: str) -> None:
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        self._xgb          = data["model"]
        self.feature_names = data.get("feature_names", self.feature_names)
        print(f"[XGB] Model loaded from {pkl_path}")

    def summary(self) -> None:
        n_trees = self._xgb.best_iteration + 1 if self._xgb else self.n_estimators
        print(f"""
Model Summary  [XGBoost]
─────────────────────────────────────
  Trees (best iter) : {n_trees}
  Max depth         : {self.max_depth}
  Learning rate     : {self.learning_rate}
  Subsample         : {self.subsample}
  Colsample/tree    : {self.colsample_bytree}
  Min child weight  : {self.min_child_weight}
  Early stop rounds : {self.early_stopping_rounds}
  L1 / L2           : {self.reg_alpha} / {self.reg_lambda}
  N features        : {self.n_features}
  Excluded cols     : {self.exclude_cols}
─────────────────────────────────────
""")

    @classmethod
    def from_config(cls, config: dict, n_features: int) -> "XGBPowerModel":
        m = config["model"]
        return cls(
            n_features            = n_features,
            n_estimators          = m.get("n_estimators",          1000),
            max_depth             = m.get("max_depth",             6),
            learning_rate         = m.get("learning_rate",         0.05),
            subsample             = m.get("subsample",             0.8),
            colsample_bytree      = m.get("colsample_bytree",      0.8),
            min_child_weight      = m.get("min_child_weight",      10),
            early_stopping_rounds = m.get("early_stopping_rounds", 50),
            reg_alpha             = m.get("reg_alpha",             0.0),
            reg_lambda            = m.get("reg_lambda",            1.0),
            tree_method           = m.get("tree_method",           "hist"),
            random_state          = m.get("random_state",          42),
            exclude_cols          = m.get("xgb_exclude_cols",      []),
            feature_names         = config["data"].get("feature_columns", []),
            output_dir            = config["paths"]["output_dir"],
        )

    # ------------------------------------------------------------------
    # ONNX export
    # ------------------------------------------------------------------

    def export_onnx(self, n_features_actual: int) -> str:
        """
        XGBoost does not support true ONNX export without onnxmltools, which
        requires a separate registered converter not available via skl2onnx.
        save_model(".onnx") writes XGBoost binary format — not real ONNX protobuf.

        Instead we export two portable formats:
          xgb_model.json   — XGBoost JSON format, loadable by C++ xgboost library
                             and by any XGBoost >= 1.0 binding (Python, R, Java…)
          xgb_model.ubj    — XGBoost Universal Binary JSON (compact binary, C++ ORT
                             alternative for deployment)

        For true ONNX, install onnxmltools:
            pip install onnxmltools
        and call export_onnx_via_onnxmltools() below.
        """
        self._check_fitted()

        # JSON export — primary portable format
        json_path = os.path.join(self.output_dir, "xgb_model.json")
        self._xgb.get_booster().save_model(json_path)
        print(f"[XGB] Model saved (JSON)  → {json_path}")

        # UBJ export — compact binary, same content
        ubj_path = os.path.join(self.output_dir, "xgb_model.ubj")
        self._xgb.get_booster().save_model(ubj_path)
        print(f"[XGB] Model saved (UBJ)   → {ubj_path}")

        # Attempt true ONNX via onnxmltools if available
        onnx_path = self._try_onnxmltools_export(n_features_actual)

        return onnx_path or json_path

    def _try_onnxmltools_export(self, n_features: int) -> str:
        """
        Attempt ONNX export via onnxmltools (optional dependency).
        Returns the onnx path on success, empty string if not available.
        Install with: pip install onnxmltools
        """
        try:
            import onnxmltools
            from onnxmltools.convert import convert_xgboost
            from onnxmltools.convert.common.data_types import FloatTensorType
        except ImportError:
            print("[XGB] ℹ onnxmltools not installed — skipping ONNX export.")
            print("      To enable: pip install onnxmltools")
            return ""

        print("[XGB] Exporting to ONNX via onnxmltools...")
        initial_type = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model   = convert_xgboost(self._xgb, initial_types=initial_type)

        onnx_path = os.path.join(self.output_dir, "xgb_model.onnx")
        Path(onnx_path).write_bytes(onnx_model.SerializeToString())
        print(f"[XGB] ONNX model saved    → {onnx_path}")
        self._validate_onnx(onnx_path, n_features)
        return onnx_path

    def _validate_onnx(self, onnx_path: str, n_features: int) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            print("[XGB] ⚠ onnxruntime not installed — skipping ORT validation.")
            return
        sess    = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        iname   = sess.get_inputs()[0].name
        X_fake  = np.random.randn(4, n_features).astype(np.float32)
        xgb_out = self._xgb.predict(X_fake)
        ort_out = sess.run(None, {iname: X_fake})[0].ravel()
        delta   = np.max(np.abs(xgb_out - ort_out))
        if delta > 1e-3:
            print(f"[XGB] ⚠ ORT vs XGB max |Δ| = {delta:.4f} — check export.")
        else:
            print(f"[XGB] ✓ ORT matches XGB (max |Δ| = {delta:.5f})")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self._xgb is None:
            raise RuntimeError("XGBPowerModel: call fit() before predict() or save().")

    def _print_feature_importance(self):
        if not self.feature_names or self._xgb is None:
            return
        importances = self._xgb.feature_importances_
        pairs = sorted(
            zip(self.feature_names, importances),
            key=lambda x: -x[1],
        )
        print("[XGB] Feature importance (gain-based, top 20):")
        for name, imp in pairs[:20]:
            bar = "█" * int(imp * 40)
            print(f"  {name:<30} {imp:.4f}  {bar}")
        if len(pairs) > 20:
            print(f"  ... ({len(pairs) - 20} more features)")