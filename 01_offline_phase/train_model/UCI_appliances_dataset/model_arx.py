"""
model_arx.py
------------
ARX (AutoRegressive with eXogenous inputs) power forecaster implementing BaseModel.

What ARX is
───────────
An ARX model is a linear regression that predicts the next value of a target
time-series from:

  1. Its own past values  (autoregressive part — the AR in ARX)
       y[t-1], y[t-2], …, y[t-p]         where p = ar_order

  2. Exogenous inputs at the current (and optionally past) timestep
       u[t], u[t-1], …, u[t-q]           where q = exog_lag (usually 0)

So the prediction equation is:

    ŷ[t] = Σ a_i · y[t-i]   (i=1..p)
           + Σ b_j · u[t-j] (j=0..q)
           + c

The parameters (a_i, b_j, c) are found by ordinary least squares (Ridge
regression for numerical stability).

Why ARX alongside RF / XGB
───────────────────────────
• Interpretable: the a_i coefficients directly tell you "how much does
  the power 3 steps ago affect now?" — something a forest can't say.
• Fast: training is a single matrix solve — milliseconds on large datasets.
• Good baseline: if RF / XGB are not much better than ARX, the problem is
  simpler than it looks (linear autoregressive structure dominates).
• Exportable: the weight vector is a tiny float array — trivial to deploy
  in C++ or microcontrollers without ONNX or any runtime library.

Architecture / Feature construction
─────────────────────────────────────
The pipeline already supports lag_target_steps (e.g. [1,2,3,6,12]) and
rf_flatten_window.  ARX uses the same flat arrays the RF/XGB path produces:
  X_flat shape = [N, n_flat_features]  (may include lagged target columns)
  y_flat shape = [N]

If lag_target_steps is set in config (recommended), the lagged-target
features are already in X_flat — ARX simply treats them as any other input.
If lag_target_steps is NOT set, the ARX model adds its own AR columns
internally from y_train (controlled by ar_order config key).

Config keys used (from config["model"]):
    type            : "arx"
    ar_order        : int   (default 12)  — lags to use if pipeline does not
                                            supply lag_target_steps.  When
                                            lag_target_steps IS set, the
                                            pipeline-provided columns take
                                            precedence and ar_order is ignored.
    alpha           : float (default 1.0) — Ridge L2 regularisation strength
    fit_intercept   : bool  (default True)
    arx_exclude_cols: list  (default [])  — columns to drop before fitting

ONNX / export
─────────────
ARX is just a Ridge (sklearn linear model), so skl2onnx can export it
exactly like RF.  export_onnx() handles this.

Outputs (in addition to shared pipeline outputs):
    arx_model.onnx              ONNX graph for C++ ORT inference
    arx_coefficients.txt        [n_features+1] plain-text coefficients
                                 (first row = intercept, rest = weights)
                                 Useful for deploying without any runtime.
"""

import os
import pickle
import time
from pathlib import Path

import numpy as np

from base_model import BaseModel


class ARXPowerModel(BaseModel):

    def __init__(
        self,
        n_features:      int,
        ar_order:        int   = 12,
        alpha:           float = 1.0,
        fit_intercept:   bool  = True,
        exclude_cols:    list  = None,
        feature_names:   list  = None,
        output_dir:      str   = "./training_output_arx",
    ):
        self.n_features    = n_features
        self.ar_order      = ar_order
        self.alpha         = alpha
        self.fit_intercept = fit_intercept
        self.exclude_cols  = exclude_cols or []
        self.feature_names = feature_names or []
        self.output_dir    = output_dir

        self._ridge = None   # set after fit()

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
        """
        X_train/X_val : [N, n_flat_features]  normalised
        y_train/y_val : [N]                   normalised

        If the feature matrix already contains lagged-target columns
        (added by DataPipeline via lag_target_steps), they are used as-is.
        Otherwise the model is a pure ARX using only the exogenous features
        together with ar_order columns it builds internally — but that path
        requires the caller to ensure y_train is in chronological order and
        that seq_len >= ar_order (handled by the config recommendation below).

        Returns a history dict compatible with TrainingExporter.
        """
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_squared_error

        has_pipeline_lags = self._has_lag_columns()

        print(f"[ARX] Training with params:")
        print(f"  alpha          = {self.alpha}")
        print(f"  fit_intercept  = {self.fit_intercept}")
        print(f"  ar_order       = {self.ar_order}  "
              f"{'(pipeline lags used — ar_order ignored)' if has_pipeline_lags else '(building AR columns internally)'}")
        print(f"  n_features     = {X_train.shape[1]}  (after exclusions)")

        if has_pipeline_lags:
            X_tr = X_train
            X_va = X_val
        else:
            # Build AR columns internally and prepend them.
            # Note: this path is less accurate than using pipeline lags because
            # the internal AR features are constructed naively (no proper
            # chronological alignment across the train/val boundary).
            print(f"[ARX] ⚠  No lagged-target columns found in features. "
                  f"Building {self.ar_order} internal AR lags from y_train.")
            print(f"[ARX]    Recommended: add lag_target_steps to config for proper alignment.")
            X_tr = self._prepend_ar_lags(X_train, y_train, self.ar_order)
            X_va = self._prepend_ar_lags(X_val,   y_val,   self.ar_order)

        self._ridge = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept)

        t0 = time.time()
        self._ridge.fit(X_tr, y_train)
        elapsed = time.time() - t0

        train_loss = float(mean_squared_error(y_train, self._ridge.predict(X_tr)))
        val_loss   = float(mean_squared_error(y_val,   self._ridge.predict(X_va)))

        print(f"[ARX] Training done in {elapsed:.3f} s")
        print(f"[ARX] Train MSE (normalised): {train_loss:.6f}")
        print(f"[ARX] Val   MSE (normalised): {val_loss:.6f}")

        # Save plain-text coefficients for lightweight C++ deployment
        self._save_coefficients()

        # Print the most influential features (by |weight|)
        self._print_top_weights()

        return {
            "train_loss":      [train_loss],
            "val_loss":        [val_loss],
            "lr_history":      [0.0],
            "best_epoch":      1,
            "best_val_loss":   val_loss,
            "training_time_s": elapsed,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: [N, n_features] normalised → [N] normalised predictions."""
        self._check_fitted()
        return self._ridge.predict(X)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump({
                "model":         self._ridge,
                "feature_names": self.feature_names,
                "n_features":    self.n_features,
            }, f)
        print(f"[ARX] Model saved → {pkl_path}")

    def load(self, path: str) -> None:
        pkl_path = path.replace(".pt", ".pkl")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        self._ridge        = data["model"]
        self.feature_names = data.get("feature_names", self.feature_names)
        print(f"[ARX] Model loaded from {pkl_path}")

    def summary(self) -> None:
        n_coef = len(self._ridge.coef_) if self._ridge is not None else self.n_features
        print(f"""
Model Summary  [ARX — Ridge Regression]
─────────────────────────────────────
  Ridge alpha     : {self.alpha}
  Fit intercept   : {self.fit_intercept}
  AR order        : {self.ar_order}  (used only if no pipeline lags)
  N features      : {self.n_features}
  N coefficients  : {n_coef}
  Excluded cols   : {self.exclude_cols}
─────────────────────────────────────
""")

    @classmethod
    def from_config(cls, config: dict, n_features: int) -> "ARXPowerModel":
        m = config["model"]
        return cls(
            n_features    = n_features,
            ar_order      = m.get("ar_order",          12),
            alpha         = m.get("alpha",              1.0),
            fit_intercept = m.get("fit_intercept",      True),
            exclude_cols  = m.get("arx_exclude_cols",   []),
            feature_names = config["data"].get("feature_columns", []),
            output_dir    = config["paths"]["output_dir"],
        )

    # ------------------------------------------------------------------
    # ONNX export
    # ------------------------------------------------------------------

    def export_onnx(self, n_features_actual: int) -> str:
        """
        Export the trained Ridge model to ONNX format using skl2onnx.
        ARX is a linear model so the ONNX graph is a single MatMul + Add —
        extremely small and fast to execute in C++.

        Returns the path of the saved .onnx file, or "" on failure.
        """
        self._check_fitted()
        try:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType
        except ImportError:
            print("[ARX] ⚠ skl2onnx not installed — skipping ONNX export.")
            print("    pip install skl2onnx")
            return ""

        print("[ARX] Exporting to ONNX (opset 13)...")
        initial_type = [("float_input", FloatTensorType([None, n_features_actual]))]
        onnx_model   = convert_sklearn(self._ridge, initial_types=initial_type, target_opset=13)

        onnx_path = os.path.join(self.output_dir, "arx_model.onnx")
        Path(onnx_path).write_bytes(onnx_model.SerializeToString())
        print(f"[ARX] ONNX model saved → {onnx_path}")

        self._validate_onnx(onnx_path, n_features_actual)
        return onnx_path

    def _validate_onnx(self, onnx_path: str, n_features: int) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            print("[ARX] ⚠ onnxruntime not installed — skipping ORT validation.")
            return

        sess    = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        iname   = sess.get_inputs()[0].name
        X_fake  = np.random.randn(4, n_features).astype(np.float32)
        sk_out  = self._ridge.predict(X_fake.astype(np.float64))
        ort_out = sess.run(None, {iname: X_fake})[0].ravel()
        delta   = np.max(np.abs(sk_out - ort_out))
        if delta > 1e-4:
            print(f"[ARX] ⚠ ORT vs Ridge max |Δ| = {delta:.6f} — check export.")
        else:
            print(f"[ARX] ✓ ORT matches Ridge (max |Δ| = {delta:.6f})")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self._ridge is None:
            raise RuntimeError("ARXPowerModel: call fit() before predict() or save().")

    def _has_lag_columns(self) -> bool:
        """Return True if any feature name looks like a pipeline lag column."""
        return any("_lag" in name for name in self.feature_names)

    @staticmethod
    def _prepend_ar_lags(X: np.ndarray, y: np.ndarray, p: int) -> np.ndarray:
        """
        Build p AR lag columns from y and prepend them to X.
        Row i gets [y[i-1], y[i-2], …, y[i-p]] clipped to [0, i-1].
        The first p rows are padded with zeros (same effect as if the
        series started from zero before the window).

        This is a fallback path — using lag_target_steps in config is
        preferred because it aligns lags properly across the train/val/test
        split and exposes them to the normalizer.
        """
        N = len(y)
        ar_cols = np.zeros((N, p), dtype=np.float32)
        for i in range(N):
            for k in range(1, p + 1):
                if i - k >= 0:
                    ar_cols[i, k - 1] = y[i - k]
        return np.concatenate([ar_cols, X], axis=1)

    def _save_coefficients(self) -> str:
        """
        Save model weights to arx_coefficients.txt.
        Format (one value per line):
            intercept   (first line)
            w_0         (weight for feature 0)
            w_1
            …
        This is enough to reproduce the model in C++ with a simple dot product.
        """
        if self._ridge is None:
            return ""

        os.makedirs(self.output_dir, exist_ok=True)
        coef_path = os.path.join(self.output_dir, "arx_coefficients.txt")

        intercept = np.atleast_1d(self._ridge.intercept_)
        weights   = self._ridge.coef_.flatten()

        # Build header comments
        header_lines = ["# ARX model coefficients (Ridge regression)"]
        header_lines.append("# Line 1 : intercept")
        if self.feature_names:
            for i, name in enumerate(self.feature_names):
                header_lines.append(f"# Line {i + 2:>4} : {name}")
        else:
            header_lines.append("# Lines 2+ : feature weights (index order)")

        with open(coef_path, "w") as f:
            f.write("\n".join(header_lines) + "\n")
            np.savetxt(f, np.concatenate([intercept, weights]))

        print(f"[ARX] Coefficients saved → {coef_path}  "
              f"({len(weights)} weights + intercept)")
        return coef_path

    def _print_top_weights(self, top_n: int = 20) -> None:
        """Print the features with the largest absolute weights."""
        if not self.feature_names or self._ridge is None:
            return
        weights = self._ridge.coef_.flatten()
        pairs   = sorted(
            zip(self.feature_names, weights),
            key=lambda x: -abs(x[1]),
        )
        print(f"[ARX] Top {min(top_n, len(pairs))} features by |weight|:")
        for name, w in pairs[:top_n]:
            sign = "+" if w >= 0 else "-"
            bar  = "█" * int(abs(w) * 20)
            print(f"  {name:<30}  {sign}{abs(w):.4f}  {bar}")
        if len(pairs) > top_n:
            print(f"  … ({len(pairs) - top_n} more features)")