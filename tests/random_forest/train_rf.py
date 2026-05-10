# train_rf.py
# Random Forest for Tetuan City Power Consumption - Zone 1
# Mirrors the project's existing train_real.py pipeline style.
#
# INPUT  : preprocessing_phase_output/cleaned_power_data.csv
# OUTPUTS:
#   rf_output/rf_model.pkl          (sklearn model, for reference)
#   rf_output/rf_model.onnx         (ONNX export, plug into ONNXModel adapter)
#   rf_output/rf_norm_mean.txt      (feature means, for C++ normalisation)
#   rf_output/rf_norm_std.txt       (feature stds,  for C++ normalisation)
#   rf_output/rf_metrics.txt        (MAE / RMSE / R² on test set)
#   rf_output/rf_feature_importance.png
#   rf_output/rf_predictions.png

# ============================================================
# IMPORTS
# ============================================================

import os
import time
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH  = '/home/andrei28/FDL2026/lstm_systemc/preprocessing_phase_output/cleaned_power_data.csv'
OUTPUT_DIR = 'rf_output'
TARGET_COL = 'zone1_power'

# Random Forest hyperparameters
# -----------------------------------------------------------
# n_estimators=200  : good bias-variance tradeoff on ~50k rows
# max_depth=20      : prevents overfitting, keeps inference fast
# min_samples_leaf=4: smooths noisy leaves
# n_jobs=-1         : use all CPU cores -> training ~10-20 s on a modern machine
# -----------------------------------------------------------
RF_PARAMS = dict(
    n_estimators   = 200,
    max_depth      = 20,
    min_samples_leaf = 4,
    max_features   = 'sqrt',   # classic RF heuristic
    random_state   = 42,
    n_jobs         = -1,
    verbose        = 1,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("RANDOM FOREST TRAINING PIPELINE - TETUAN POWER CONSUMPTION")
print("=" * 70)

# ============================================================
# STEP 1 - LOAD DATA
# ============================================================

print("\n[STEP 1] Loading preprocessed dataset...")

df = pd.read_csv(DATA_PATH)

print(f"  Shape : {df.shape}")
print(f"  Columns: {df.columns.tolist()}")

# ============================================================
# STEP 2 - FEATURE SELECTION
# ============================================================

print("\n[STEP 2] Selecting features...")

# Same 11 features used by the LSTM so comparison is fair.
# RF is instantaneous (no sliding window) -> each row is one sample.
FEATURE_COLS = [
    'temp_outdoor',
    'humidity',
    'wind_speed',
    'solar_rad',
    'rainfall',
    'zone2_power',   # cross-zone correlation is strong
    'zone3_power',
    'hour_sin',
    'hour_cos',
    'dow_sin',
    'dow_cos',
]

available = [c for c in FEATURE_COLS if c in df.columns]
missing   = [c for c in FEATURE_COLS if c not in df.columns]

if missing:
    print(f"  ⚠️  Missing columns (will be skipped): {missing}")

print(f"  Using {len(available)} features: {available}")

X = df[available].values
y = df[TARGET_COL].values

print(f"\n  X shape: {X.shape}")
print(f"  y shape: {y.shape}")
print(f"  y  min/mean/max: {y.min():.0f} / {y.mean():.0f} / {y.max():.0f}")

# ============================================================
# STEP 3 - NORMALISATION
# ============================================================

print("\n[STEP 3] Normalising features (StandardScaler)...")

# NOTE: RF does NOT need normalisation for accuracy —
# tree splits are scale-invariant. We normalise anyway so
# the ONNX model receives the same scaled input as the LSTM,
# making the C++ feeding logic identical for both models.

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# Save normalisation params for C++ side
np.savetxt(os.path.join(OUTPUT_DIR, 'rf_norm_mean.txt'), scaler_X.mean_)
np.savetxt(os.path.join(OUTPUT_DIR, 'rf_norm_std.txt'),  scaler_X.scale_)
np.savetxt(os.path.join(OUTPUT_DIR, 'rf_target_mean.txt'), [scaler_y.mean_[0]])
np.savetxt(os.path.join(OUTPUT_DIR, 'rf_target_std.txt'),  [scaler_y.scale_[0]])

print("  ✅ Scaler params saved")

# ============================================================
# STEP 4 - TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n[STEP 4] Splitting dataset (70% train / 15% val / 15% test)...")

# Temporal split: no shuffling to avoid look-ahead bias
n = len(X_scaled)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

X_train, y_train = X_scaled[:train_end],  y_scaled[:train_end]
X_val,   y_val   = X_scaled[train_end:val_end], y_scaled[train_end:val_end]
X_test,  y_test  = X_scaled[val_end:],    y_scaled[val_end:]

print(f"  Train : {X_train.shape[0]} samples")
print(f"  Val   : {X_val.shape[0]}   samples")
print(f"  Test  : {X_test.shape[0]}  samples")

# ============================================================
# STEP 5 - TRAINING
# ============================================================

print("\n[STEP 5] Training Random Forest...")
print(f"  Params: {RF_PARAMS}")
print("  (n_jobs=-1 -> all cores used)")

rf = RandomForestRegressor(**RF_PARAMS)

t0 = time.time()
rf.fit(X_train, y_train)
elapsed = time.time() - t0

print(f"\n  ✅ Training completed in {elapsed:.1f} seconds")

# ============================================================
# STEP 6 - EVALUATION
# ============================================================

print("\n[STEP 6] Evaluating on validation and test sets...")

def evaluate(model, scaler_y, X, y_scaled, tag):
    y_pred_scaled = model.predict(X)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_true = scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"  [{tag}]  MAE={mae:.1f} W   RMSE={rmse:.1f} W   R²={r2:.4f}")
    return y_true, y_pred, mae, rmse, r2

_, _,   mae_v, rmse_v, r2_v = evaluate(rf, scaler_y, X_val,  y_val,  'VAL ')
y_true, y_pred, mae_t, rmse_t, r2_t = evaluate(rf, scaler_y, X_test, y_test, 'TEST')

# Save metrics
metrics_path = os.path.join(OUTPUT_DIR, 'rf_metrics.txt')
with open(metrics_path, 'w') as f:
    f.write(f"Random Forest - Zone 1 Power Consumption\n")
    f.write(f"Training time : {elapsed:.1f} s\n")
    f.write(f"n_estimators  : {RF_PARAMS['n_estimators']}\n")
    f.write(f"max_depth     : {RF_PARAMS['max_depth']}\n")
    f.write(f"\nValidation\n")
    f.write(f"  MAE  : {mae_v:.2f} W\n")
    f.write(f"  RMSE : {rmse_v:.2f} W\n")
    f.write(f"  R²   : {r2_v:.4f}\n")
    f.write(f"\nTest\n")
    f.write(f"  MAE  : {mae_t:.2f} W\n")
    f.write(f"  RMSE : {rmse_t:.2f} W\n")
    f.write(f"  R²   : {r2_t:.4f}\n")
print(f"\n  ✅ Metrics saved to {metrics_path}")

# ============================================================
# STEP 7 - FEATURE IMPORTANCE PLOT
# ============================================================

print("\n[STEP 7] Plotting feature importance...")

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(available)), importances[indices])
ax.set_xticks(range(len(available)))
ax.set_xticklabels([available[i] for i in indices], rotation=45, ha='right')
ax.set_title('Random Forest - Feature Importance')
ax.set_ylabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'rf_feature_importance.png'), dpi=150)
plt.close()
print("  ✅ Saved rf_feature_importance.png")

# ============================================================
# STEP 8 - PREDICTION PLOT
# ============================================================

print("\n[STEP 8] Plotting predictions vs actual (first 500 test samples)...")

n_plot = min(500, len(y_true))
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(y_true[:n_plot],  label='Actual',    alpha=0.8, linewidth=0.8)
ax.plot(y_pred[:n_plot],  label='Predicted', alpha=0.8, linewidth=0.8)
ax.set_title(f'RF Predictions vs Actual — Test Set  (MAE={mae_t:.0f} W, R²={r2_t:.3f})')
ax.set_ylabel('Zone 1 Power (W)')
ax.set_xlabel('Sample')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'rf_predictions.png'), dpi=150)
plt.close()
print("  ✅ Saved rf_predictions.png")

# ============================================================
# STEP 9 - SAVE SKLEARN MODEL (pickle, for reference)
# ============================================================

print("\n[STEP 9] Saving sklearn model (pickle)...")

pkl_path = os.path.join(OUTPUT_DIR, 'rf_model.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump({'model': rf, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
                 'features': available}, f)
print(f"  ✅ Saved {pkl_path}")

# ============================================================
# STEP 10 - ONNX EXPORT (CORRECTED)
# ============================================================

print("\n[STEP 10] Exporting to ONNX...")

try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    n_features = len(available)
    initial_type = [('float_input', FloatTensorType([None, n_features]))]

    # Remove the problematic 'zipmap' option for regressor
    onnx_model = convert_sklearn(
        rf,
        initial_types=initial_type,
        target_opset=12,  # Good balance of compatibility and features
    )

    onnx_path = os.path.join(OUTPUT_DIR, 'rf_model.onnx')
    with open(onnx_path, 'wb') as f:
        f.write(onnx_model.SerializeToString())

    print(f"  ✅ ONNX model saved to {onnx_path}")
    print(f"  Input  : float[N, {n_features}]  (window_size=1, instantaneous)")
    print(f"  Output : float[N, 1]")

except ImportError:
    print("  ⚠️  skl2onnx not installed. Run: pip install skl2onnx")
    print("      Skipping ONNX export. Pickle model still available.")
except Exception as e:
    print(f"  ⚠️  ONNX export failed: {e}")
    print("      Pickle model still available.")

# ============================================================
# STEP 11 - QUICK ONNX VALIDATION
# ============================================================

print("\n[STEP 11] Validating ONNX model with onnxruntime...")

try:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path)
    input_name = sess.get_inputs()[0].name

    # Feed one normalised test sample
    sample = X_test[:1].astype(np.float32)
    ort_pred_scaled = sess.run(None, {input_name: sample})[0].ravel()[0]
    ort_pred = scaler_y.inverse_transform([[ort_pred_scaled]])[0][0]
    sk_pred  = scaler_y.inverse_transform(rf.predict(X_test[:1]).reshape(-1,1))[0][0]

    print(f"  sklearn  prediction : {sk_pred:.2f} W")
    print(f"  ONNX     prediction : {ort_pred:.2f} W")
    print(f"  Δ                   : {abs(ort_pred - sk_pred):.4f} W  {'✅ OK' if abs(ort_pred-sk_pred)<1 else '⚠️ mismatch'}")

except Exception as e:
    print(f"  ⚠️  ONNX validation skipped: {e}")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Training time      : {elapsed:.1f} s")
print(f"  Test MAE           : {mae_t:.1f} W")
print(f"  Test RMSE          : {rmse_t:.1f} W")
print(f"  Test R²            : {r2_t:.4f}")
print(f"\n  Output files in    : {OUTPUT_DIR}/")
print(f"    rf_model.onnx         <- plug into ONNXModel (window_size=1)")
print(f"    rf_norm_mean.txt      <- feature normalisation means")
print(f"    rf_norm_std.txt       <- feature normalisation stds")
print(f"    rf_target_mean.txt    <- target denormalisation mean")
print(f"    rf_target_std.txt     <- target denormalisation std")
print(f"    rf_metrics.txt        <- evaluation results")
print(f"    rf_feature_importance.png")
print(f"    rf_predictions.png")
print("=" * 70)
print("✅ PIPELINE COMPLETE")