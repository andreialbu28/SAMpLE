"""
train_rf.py
-----------
Train a Random Forest on the Tetuan power-consumption dataset, export it
to ONNX, and dump a self-contained test set the C++ simulator can read.

Output directory: rf_artifacts/

Files produced:
    rf_model.onnx          ONNX model (input float[N,11] -> output float[N,1])
    rf_norm_mean.txt       Feature StandardScaler means (one per line, 11 lines)
    rf_norm_std.txt        Feature StandardScaler stds  (one per line, 11 lines)
    rf_target_mean.txt     Target scaler mean   (single value)
    rf_target_std.txt      Target scaler std    (single value)
    test_set.csv           Held-out rows: 11 raw features + zone1_power column
    rf_metrics.txt         Evaluation report (sklearn vs ONNX Runtime)
"""

import os
import sys
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Either point this at your existing cleaned CSV or at the raw Tetuan CSV.
# We accept both layouts: the script auto-detects.
DEFAULT_CLEANED_CSV = "/home/andrei28/FDL2026/lstm_systemc/preprocessing_phase_output/cleaned_power_data.csv"
DEFAULT_RAW_CSV     = "Tetuan City power consumption.csv"

OUTPUT_DIR = Path("rf_artifacts")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_COL   = "zone1_power"
FEATURE_COLS = [
    "temp_outdoor",
    "humidity",
    "wind_speed",
    "solar_rad",
    "rainfall",
    "zone2_power",
    "zone3_power",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

RF_PARAMS = dict(
    n_estimators     = 200,
    max_depth        = 20,
    min_samples_leaf = 4,
    max_features     = "sqrt",
    random_state     = 42,
    n_jobs           = -1,
    verbose          = 0,
)

# ---------------------------------------------------------------------------
# Loader: works on both the cleaned dataframe and the raw Tetuan CSV
# ---------------------------------------------------------------------------

def load_dataset() -> pd.DataFrame:
    """Return a dataframe with all FEATURE_COLS + TARGET_COL columns."""
    if os.path.exists(DEFAULT_CLEANED_CSV):
        print(f"[load] Reading cleaned dataset: {DEFAULT_CLEANED_CSV}")
        df = pd.read_csv(DEFAULT_CLEANED_CSV)
        if all(c in df.columns for c in FEATURE_COLS + [TARGET_COL]):
            return df

    if os.path.exists(DEFAULT_RAW_CSV):
        print(f"[load] Reading raw Tetuan dataset: {DEFAULT_RAW_CSV}")
        df = pd.read_csv(DEFAULT_RAW_CSV)
        df.columns = [
            "timestamp", "temp_outdoor", "humidity", "wind_speed",
            "solar_rad", "rainfall",
            "zone1_power", "zone2_power", "zone3_power",
        ]
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce",
                                          format="mixed", dayfirst=False)
        df = df.dropna(subset=["timestamp"]).reset_index(drop=True)

        # Cyclical time features
        h  = df["timestamp"].dt.hour
        dw = df["timestamp"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h  / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * h  / 24.0)
        df["dow_sin"]  = np.sin(2 * np.pi * dw /  7.0)
        df["dow_cos"]  = np.cos(2 * np.pi * dw /  7.0)
        return df

    sys.exit(
        f"ERROR: cannot find {DEFAULT_CLEANED_CSV} or {DEFAULT_RAW_CSV}. "
        "Place one of them in the working directory."
    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Random Forest training + ONNX export")
    print("=" * 70)

    df = load_dataset()
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: dataset is missing columns: {missing}")

    print(f"[load] rows={len(df)}  features={len(FEATURE_COLS)}")

    # -----------------------------------------------------------------------
    # Train / val / test split (temporal, no shuffle)
    # -----------------------------------------------------------------------
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)

    n = len(X)
    i_train = int(n * 0.70)
    i_val   = int(n * 0.85)

    X_train, y_train = X[:i_train],          y[:i_train]
    X_val,   y_val   = X[i_train:i_val],     y[i_train:i_val]
    X_test,  y_test  = X[i_val:],            y[i_val:]

    print(f"[split] train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # -----------------------------------------------------------------------
    # Standard scaling (fit on train only)
    # -----------------------------------------------------------------------
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))

    Xtr = scaler_X.transform(X_train)
    Xv  = scaler_X.transform(X_val)
    Xte = scaler_X.transform(X_test)

    ytr = scaler_y.transform(y_train.reshape(-1, 1)).ravel()
    yv  = scaler_y.transform(y_val.reshape(-1, 1)).ravel()
    yte = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Persist scaler params for the C++ side
    np.savetxt(OUTPUT_DIR / "rf_norm_mean.txt",   scaler_X.mean_)
    np.savetxt(OUTPUT_DIR / "rf_norm_std.txt",    scaler_X.scale_)
    np.savetxt(OUTPUT_DIR / "rf_target_mean.txt", [scaler_y.mean_[0]])
    np.savetxt(OUTPUT_DIR / "rf_target_std.txt",  [scaler_y.scale_[0]])

    # -----------------------------------------------------------------------
    # Train
    # -----------------------------------------------------------------------
    print(f"[train] {RF_PARAMS}")
    rf = RandomForestRegressor(**RF_PARAMS)
    t0 = time.time()
    rf.fit(Xtr, ytr)
    dt = time.time() - t0
    print(f"[train] done in {dt:.1f} s")

    # -----------------------------------------------------------------------
    # Sklearn evaluation
    # -----------------------------------------------------------------------
    def eval_set(X_, y_scaled_, name):
        pred_s = rf.predict(X_)
        pred   = scaler_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()
        actual = scaler_y.inverse_transform(y_scaled_.reshape(-1, 1)).ravel()
        mae    = mean_absolute_error(actual, pred)
        rmse   = np.sqrt(mean_squared_error(actual, pred))
        r2     = r2_score(actual, pred)
        print(f"  [{name}] MAE={mae:.1f} W  RMSE={rmse:.1f} W  R²={r2:.4f}")
        return mae, rmse, r2, pred, actual

    print("\n[eval-sklearn]")
    eval_set(Xtr, ytr, "train")
    eval_set(Xv,  yv,  "val  ")
    mae, rmse, r2, pred_test, actual_test = eval_set(Xte, yte, "test ")

    # -----------------------------------------------------------------------
    # ONNX export
    # -----------------------------------------------------------------------
    print("\n[export] converting to ONNX...")
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input",
                     FloatTensorType([None, len(FEATURE_COLS)]))]
    # NOTE: 'zipmap' applies only to classifiers — regressors return a plain
    # float tensor by default. We pass no options for regressors.
    onnx_model = convert_sklearn(
        rf,
        initial_types=initial_type,
    )
    onnx_path = OUTPUT_DIR / "rf_model.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    print(f"[export] {onnx_path}")

    # -----------------------------------------------------------------------
    # ONNX Runtime sanity check vs sklearn (single sample)
    # -----------------------------------------------------------------------
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path),
                                 providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    sample_norm = Xte[:1].astype(np.float32)
    out_norm = sess.run(None, {iname: sample_norm})[0].ravel()[0]
    onnx_pred = float(scaler_y.inverse_transform([[out_norm]])[0][0])
    sk_pred   = float(scaler_y.inverse_transform(
        rf.predict(Xte[:1]).reshape(-1, 1))[0][0])
    print(f"[sanity] sklearn={sk_pred:.2f} W   ONNX={onnx_pred:.2f} W   "
          f"|Δ|={abs(sk_pred - onnx_pred):.4f}")

    # -----------------------------------------------------------------------
    # Test set CSV (raw, un-normalised) for the simulator
    # -----------------------------------------------------------------------
    test_df = pd.DataFrame(X_test, columns=FEATURE_COLS)
    test_df[TARGET_COL] = y_test
    test_csv = OUTPUT_DIR / "test_set.csv"
    test_df.to_csv(test_csv, index=False)
    print(f"[csv]    test set written -> {test_csv}  ({len(test_df)} rows)")

    # -----------------------------------------------------------------------
    # Save metrics + plots
    # -----------------------------------------------------------------------
    with open(OUTPUT_DIR / "rf_metrics.txt", "w") as fh:
        fh.write(f"training_time_sec : {dt:.1f}\n")
        fh.write(f"test_MAE_W        : {mae:.2f}\n")
        fh.write(f"test_RMSE_W       : {rmse:.2f}\n")
        fh.write(f"test_R2           : {r2:.4f}\n")

    n_plot = min(500, len(actual_test))
    plt.figure(figsize=(13, 4))
    plt.plot(actual_test[:n_plot], label="actual",    linewidth=0.9)
    plt.plot(pred_test  [:n_plot], label="predicted", linewidth=0.9)
    plt.title(f"RF predictions (test)  MAE={mae:.0f} W  R²={r2:.3f}")
    plt.xlabel("sample"); plt.ylabel("Zone 1 power [W]")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rf_predictions.png", dpi=150)
    plt.close()

    # Pickle for reference / Python use
    with open(OUTPUT_DIR / "rf_model.pkl", "wb") as fh:
        pickle.dump({"model": rf, "scaler_X": scaler_X, "scaler_y": scaler_y,
                     "features": FEATURE_COLS}, fh)

    print("\n[done] all artifacts in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
