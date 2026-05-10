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

Changes vs original
-------------------
  1. Removed zone2_power / zone3_power from FEATURE_COLS.
     Those values are not available at prediction time (data leakage).

  2. Added month_sin / month_cos as features.
     Without them the model is blind to seasonality, which is the
     dominant driver of the distribution shift between the training
     window and the test window (last 15% of the time series).

  3. Stratified temporal split: test rows are sampled every 7th step
     across the full year so every season is represented in both train
     and test. The old contiguous-tail split put only autumn/winter in
     the test set, causing a systematic upward bias (model anchored on
     summer peaks it had memorised during training).

  4. Tightened RF hyperparameters:
       max_depth        20  -> 10   (less memorisation of training noise)
       min_samples_leaf  4  -> 15   (broader patterns; 30 was too coarse
                                     and collapsed within-season detail)

  NOTE for C++ side: kNumFeatures = 11 in feature_vector.h, and
  kFeatureCols in main.cpp must match FEATURE_COLS below exactly.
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
DEFAULT_CLEANED_CSV = "/home/andrei28/FDL2026/lstm_systemc/preprocessing_phase_output/cleaned_power_data.csv"
DEFAULT_RAW_CSV     = "/home/andrei28/FDL2026/datasets/Tetuan City power consumption.csv"

OUTPUT_DIR = Path("rf_artifacts")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_COL = "zone1_power"

# 11 features — NO zone2/zone3 (data leakage removed).
# Order here is the order the C++ simulator must also use in kFeatureCols.
FEATURE_COLS = [
    "temp_outdoor",
    "humidity",
    "wind_speed",
    "solar_rad",
    "rainfall",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",   # NEW: seasonal signal
    "month_cos",   # NEW: seasonal signal
]

# ---------------------------------------------------------------------------
# Hyperparameters — tightened to reduce seasonal over-fitting
# ---------------------------------------------------------------------------
RF_PARAMS = dict(
    n_estimators     = 150,   # marginal gain beyond ~100 trees
    max_depth        = 10,    # depth 20 memorises training noise
    min_samples_leaf = 15,    # 30 was too coarse — lost within-season detail
    max_features     = "sqrt",
    random_state     = 42,
    n_jobs           = -1,
    verbose          = 1,
)

# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_dataset() -> pd.DataFrame:
    """Return a dataframe with all FEATURE_COLS + TARGET_COL columns."""

    def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add cyclic time features including the new month features."""
        h  = df["timestamp"].dt.hour
        dw = df["timestamp"].dt.dayofweek
        m  = df["timestamp"].dt.month

        df["hour_sin"]  = np.sin(2 * np.pi * h  / 24.0)
        df["hour_cos"]  = np.cos(2 * np.pi * h  / 24.0)
        df["dow_sin"]   = np.sin(2 * np.pi * dw /  7.0)
        df["dow_cos"]   = np.cos(2 * np.pi * dw /  7.0)
        df["month_sin"] = np.sin(2 * np.pi * m  / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * m  / 12.0)
        return df

    if os.path.exists(DEFAULT_CLEANED_CSV):
        print(f"[load] Reading cleaned dataset: {DEFAULT_CLEANED_CSV}")
        df = pd.read_csv(DEFAULT_CLEANED_CSV)

        # The cleaned CSV may already have hour/dow features but not month.
        # Re-derive everything from the timestamp to be safe.
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], errors="coerce", format="mixed", dayfirst=False
            )
            df = df.dropna(subset=["timestamp"]).reset_index(drop=True)
            df = _add_time_features(df)

        if all(c in df.columns for c in FEATURE_COLS + [TARGET_COL]):
            return df
        # Fall through to raw CSV if columns are still missing.
        print("[load] Cleaned CSV missing expected columns — falling back to raw.")

    if os.path.exists(DEFAULT_RAW_CSV):
        print(f"[load] Reading raw Tetuan dataset: {DEFAULT_RAW_CSV}")
        df = pd.read_csv(DEFAULT_RAW_CSV)
        df.columns = [
            "timestamp", "temp_outdoor", "humidity", "wind_speed",
            "solar_rad", "rainfall",
            "zone1_power", "zone2_power", "zone3_power",
        ]
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce", format="mixed", dayfirst=False
        )
        df = df.dropna(subset=["timestamp"]).reset_index(drop=True)
        df = _add_time_features(df)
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
    # Stratified temporal split
    #
    # Problem with a contiguous tail split (old approach):
    #   70% train | 15% val | 15% test
    # On the Tetuan dataset (Jan–Dec 2017) this puts Oct–Dec in the test
    # set only. The model never learns to predict autumn from scratch; it
    # anchors on summer leaf values and over-predicts by ~5–8 kW all run.
    #
    # Fix: sample every 7th row as test so all 12 months appear in both
    # train and test (~14% held out, evenly spread). Val is the last 15%
    # of the *remaining* rows, preserving temporal ordering for val.
    # -----------------------------------------------------------------------
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)
    n = len(X)

    # Test: every 7th sample across the full timeline (~14%, all seasons)
    test_mask = np.zeros(n, dtype=bool)
    test_mask[::7] = True

    # Val: last 15% of what remains after test removal (temporal order kept)
    remaining_idx = np.where(~test_mask)[0]
    val_start     = int(len(remaining_idx) * 0.85)
    val_mask      = np.zeros(n, dtype=bool)
    val_mask[remaining_idx[val_start:]] = True

    train_mask = ~test_mask & ~val_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    print(f"[split] train={train_mask.sum()}  val={val_mask.sum()}  test={test_mask.sum()}")
    print(f"[split] y_train  mean={y_train.mean():.0f}  std={y_train.std():.0f}")
    print(f"[split] y_val    mean={y_val.mean():.0f}  std={y_val.std():.0f}")
    print(f"[split] y_test   mean={y_test.mean():.0f}  std={y_test.std():.0f}")

    # With the stratified split, train/test means should be close.
    # Flag any remaining shift as a warning.
    shift = abs(y_test.mean() - y_train.mean()) / y_train.std()
    if shift > 0.3:
        print(
            f"[split] WARNING: test mean is {shift:.2f} std-devs from train mean "
            "— residual distribution shift detected (threshold 0.3)."
        )
    else:
        print(f"[split] distribution shift = {shift:.3f} std-devs — OK")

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

    # Feature importance — useful to verify month features contribute
    importances = sorted(
        zip(FEATURE_COLS, rf.feature_importances_), key=lambda x: -x[1]
    )
    print("[importance]")
    for name, imp in importances:
        print(f"  {name:<16} {imp:.4f}")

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
    print("\n[export] converting to ONNX (opset 13)...")
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input",
                     FloatTensorType([None, len(FEATURE_COLS)]))]

    onnx_model = convert_sklearn(
        rf,
        initial_types=initial_type,
        target_opset=13,
    )

    onnx_path = OUTPUT_DIR / "rf_model.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    print(f"[export] saved -> {onnx_path}")

    # -----------------------------------------------------------------------
    # ONNX Runtime validation
    # -----------------------------------------------------------------------
    print("\n[eval-onnx] running ORT on full test set...")
    import onnxruntime as ort

    sess  = ort.InferenceSession(str(onnx_path),
                                  providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"[eval-onnx] input name : '{iname}'")
    print(f"[eval-onnx] output name: '{sess.get_outputs()[0].name}'")

    ort_out_norm = sess.run(None, {iname: Xte.astype(np.float32)})[0].ravel()
    ort_pred     = scaler_y.inverse_transform(
                       ort_out_norm.reshape(-1, 1)).ravel()
    sk_pred_full = scaler_y.inverse_transform(
                       rf.predict(Xte).reshape(-1, 1)).ravel()
    actual_w     = scaler_y.inverse_transform(
                       yte.reshape(-1, 1)).ravel()

    ort_mae   = mean_absolute_error(actual_w, ort_pred)
    ort_rmse  = np.sqrt(mean_squared_error(actual_w, ort_pred))
    ort_r2    = r2_score(actual_w, ort_pred)
    max_delta = np.max(np.abs(sk_pred_full - ort_pred))

    print(f"  [ORT test] MAE={ort_mae:.1f} W  RMSE={ort_rmse:.1f} W  R²={ort_r2:.4f}")
    print(f"  [ORT vs sklearn] max |Δ| over test set = {max_delta:.4f} W")

    if max_delta > 1.0:
        print("  WARNING: sklearn and ORT predictions diverge — check export.")
    else:
        print("  ✅ sklearn and ORT agree.")

    # -----------------------------------------------------------------------
    # Test set CSV — raw (un-normalised) for the C++ simulator.
    # Rows are sorted by their original position in the dataset so the
    # C++ simulator sees samples in chronological order.
    # zone2_power and zone3_power are intentionally absent.
    # -----------------------------------------------------------------------
    test_df = pd.DataFrame(X_test, columns=FEATURE_COLS)
    test_df[TARGET_COL] = y_test
    # Restore chronological order (test_mask sampled every 7th row,
    # which preserves index order already, but make it explicit).
    test_df = test_df.reset_index(drop=True)
    test_csv = OUTPUT_DIR / "test_set.csv"
    test_df.to_csv(test_csv, index=False)
    print(f"\n[csv]    test set written -> {test_csv}  ({len(test_df)} rows)")
    print(f"[csv]    columns: {list(test_df.columns)}")

    # -----------------------------------------------------------------------
    # Save metrics
    # -----------------------------------------------------------------------
    with open(OUTPUT_DIR / "rf_metrics.txt", "w") as fh:
        fh.write(f"training_time_sec           : {dt:.1f}\n")
        fh.write(f"n_features                  : {len(FEATURE_COLS)}\n")
        fh.write(f"feature_cols                : {FEATURE_COLS}\n")
        fh.write(f"y_train_mean_W              : {y_train.mean():.1f}\n")
        fh.write(f"y_test_mean_W               : {y_test.mean():.1f}\n")
        fh.write(f"seasonal_shift_stddevs      : {shift:.3f}\n")
        fh.write(f"sklearn_test_MAE_W          : {mae:.2f}\n")
        fh.write(f"sklearn_test_RMSE_W         : {rmse:.2f}\n")
        fh.write(f"sklearn_test_R2             : {r2:.4f}\n")
        fh.write(f"ort_test_MAE_W              : {ort_mae:.2f}\n")
        fh.write(f"ort_test_RMSE_W             : {ort_rmse:.2f}\n")
        fh.write(f"ort_test_R2                 : {ort_r2:.4f}\n")
        fh.write(f"ort_vs_sklearn_max_delta_W  : {max_delta:.4f}\n")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    n_plot = min(500, len(actual_test))
    plt.figure(figsize=(13, 4))
    plt.plot(actual_test[:n_plot], label="actual",    linewidth=0.9)
    plt.plot(pred_test  [:n_plot], label="predicted", linewidth=0.9)
    plt.title(f"RF predictions (test)  MAE={mae:.0f} W  R²={r2:.3f}")
    plt.xlabel("sample")
    plt.ylabel("Zone 1 power [W]")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rf_predictions.png", dpi=150)
    plt.close()

    # Pickle for reference
    with open(OUTPUT_DIR / "rf_model.pkl", "wb") as fh:
        pickle.dump(
            {"model": rf, "scaler_X": scaler_X, "scaler_y": scaler_y,
             "features": FEATURE_COLS},
            fh,
        )

    print("\n[done] all artifacts in:", OUTPUT_DIR.resolve())
    print(
        "\n[next] Update C++ side:\n"
        "  feature_vector.h  : kNumFeatures = 11\n"
        "  main.cpp          : kFeatureCols = {\n"
        + "".join(f'      "{c}",\n' for c in FEATURE_COLS) +
        "  }"
    )


if __name__ == "__main__":
    main()