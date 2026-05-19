"""
==========================================================================
PatchTST Forecasting — Tetuan City Power Consumption
GPU-accelerated + improved accuracy
==========================================================================
Changes vs original:
  • Forces CUDA usage when available (fixes Lightning GPU detection)
  • Larger model: hidden_size=128, n_heads=8, encoder_layers=3
  • More training steps + smarter early stopping
  • Mixed precision (torch.cuda.amp) via Lightning accelerator="gpu"
  • Bigger batch_size on GPU to fill VRAM
  • Scaler type switched to "standard" (better for power data)
  • ONNX export via torch.jit.trace (robust fallback when dynamo fails)
==========================================================================
"""

# ── 0. IMPORTS ─────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST
from neuralforecast.losses.pytorch import MAE

# ── 1. GPU SETUP ───────────────────────────────────────────────────────
# neuralforecast / Lightning detect GPU via environment + torch.cuda.
# If your machine has a GPU but Lightning says "GPU available: False",
# the most common fix is to install the CUDA-enabled torch wheel:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# After that the block below will automatically use the GPU.

if torch.cuda.is_available():
    DEVICE     = "cuda"
    N_GPUS     = 1
    ACCELERATOR = "gpu"
    BATCH_SIZE = 128   # fill VRAM; tune down if you get OOM
    PRECISION  = "16-mixed"   # AMP: ~2× faster on Ampere+, negligible accuracy loss
    print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    DEVICE     = "cpu"
    N_GPUS     = 0
    ACCELERATOR = "cpu"
    BATCH_SIZE = 64    # bigger than original 32 still helps on multi-core CPU
    PRECISION  = "32"
    print("⚠  No GPU found — running on CPU.")
    print("   Install CUDA torch: pip install torch --index-url https://download.pytorch.org/whl/cu121")

# ── 2. CONFIG ──────────────────────────────────────────────────────────
CSV_PATH = "/home/andrei28/FDL2026/datasets/Tetuan City power consumption.csv"

HORIZON    = 144     # 24 h ahead (10-min resolution)
INPUT_SIZE = 512     # look-back window

# Patch hyperparams
PATCH_LEN = 16
STRIDE    = 8

# ── Model size (bigger → better accuracy, slower training) ────────────
HIDDEN_SIZE    = 128   # was 64  — 2× more capacity
N_HEADS        = 8     # was 4
ENCODER_LAYERS = 3     # was 2

# ── Training ──────────────────────────────────────────────────────────
MAX_STEPS     = 3000   # was 1500; GPU makes this feasible in ~same wall time
VAL_SIZE      = 144
LR            = 5e-4   # slightly lower → more stable with larger model
DROPOUT       = 0.1
EARLY_STOP    = 10     # was 5; give the bigger model more time to converge

TARGET_COLS = [
    "Zone 1 Power Consumption",
    "Zone 2  Power Consumption",
    "Zone 3  Power Consumption",
]

ONNX_DIR = "onnx_models"

# ── 3. LOAD & FORMAT DATA ──────────────────────────────────────────────
print("=" * 60)
print("Loading dataset …")
df_raw = pd.read_csv(CSV_PATH)
df_raw["DateTime"] = pd.to_datetime(df_raw["DateTime"])
df_raw = df_raw.sort_values("DateTime").reset_index(drop=True)
print(f"  Shape : {df_raw.shape}")
print(f"  Range : {df_raw['DateTime'].min()} → {df_raw['DateTime'].max()}")

def to_long(df, col):
    return pd.DataFrame({
        "unique_id": col,
        "ds":        df["DateTime"],
        "y":         df[col].values,
    })

long_frames = [to_long(df_raw, c) for c in TARGET_COLS]
Y_df = pd.concat(long_frames, ignore_index=True)
print(f"Long-format shape: {Y_df.shape}")

TEST_SIZE = HORIZON
cutoff    = df_raw["DateTime"].iloc[-TEST_SIZE]
Y_train   = Y_df[Y_df["ds"] < cutoff].copy()
Y_test    = Y_df[Y_df["ds"] >= cutoff].copy()
print(f"Train rows: {len(Y_train)} | Test rows: {len(Y_test)}\n")

# ── 4. BUILD & TRAIN PatchTST ──────────────────────────────────────────
print("=" * 60)
print("Training PatchTST …")
print(f"  accelerator={ACCELERATOR} | batch_size={BATCH_SIZE} | "
      f"precision={PRECISION} | max_steps={MAX_STEPS}")
print(f"  hidden={HIDDEN_SIZE} | heads={N_HEADS} | layers={ENCODER_LAYERS}\n")

# neuralforecast's PatchTST passes unknown kwargs to Lightning's Trainer,
# so GPU/accelerator settings must be injected AFTER construction via trainer_kwargs.
model = PatchTST(
    h               = HORIZON,
    input_size      = INPUT_SIZE,
    patch_len       = PATCH_LEN,
    stride          = STRIDE,

    # Larger model (2x capacity vs baseline)
    hidden_size     = HIDDEN_SIZE,
    n_heads         = N_HEADS,
    encoder_layers  = ENCODER_LAYERS,

    dropout         = DROPOUT,
    revin           = True,
    loss            = MAE(),

    # Training
    max_steps       = MAX_STEPS,
    val_check_steps = 100,
    early_stop_patience_steps = EARLY_STOP,
    learning_rate   = LR,
    batch_size      = BATCH_SIZE,
    scaler_type     = "standard",
)

# Inject GPU settings into Lightning Trainer AFTER construction
# (passing them inside PatchTST() leaks them as unknown Trainer kwargs)
if N_GPUS > 0:
    model.trainer_kwargs["accelerator"] = ACCELERATOR
    model.trainer_kwargs["devices"]     = N_GPUS
    model.trainer_kwargs["precision"]   = PRECISION
else:
    model.trainer_kwargs["accelerator"] = "cpu"

nf = NeuralForecast(models=[model], freq="10min")
nf.fit(df=Y_train, val_size=VAL_SIZE)
print("Training complete.\n")

# ── 5. FORECAST ────────────────────────────────────────────────────────
print("Generating forecasts …")
forecasts = nf.predict(futr_df=None)
print(forecasts.head(10))

# ── 6. PLOT RESULTS ────────────────────────────────────────────────────
print("\nPlotting …")
fig, axes = plt.subplots(len(TARGET_COLS), 1, figsize=(14, 4 * len(TARGET_COLS)))
HIST_PLOT = 2 * HORIZON

for ax, col in zip(axes, TARGET_COLS):
    hist   = Y_df[Y_df["unique_id"] == col].tail(HIST_PLOT + TEST_SIZE)
    actual = Y_test[Y_test["unique_id"] == col]
    fc     = forecasts[forecasts["unique_id"] == col]

    ax.plot(hist["ds"].values[:-TEST_SIZE], hist["y"].values[:-TEST_SIZE],
            color="steelblue", label="History (last 48 h)", linewidth=1)
    ax.plot(actual["ds"].values, actual["y"].values,
            color="grey", linestyle="--", label="Actual (test)", linewidth=1)
    ax.plot(fc["ds"].values, fc["PatchTST"].values,
            color="tomato", label="Forecast", linewidth=1.5)

    ax.set_title(col, fontsize=11, fontweight="bold")
    ax.set_ylabel("Power (kWh)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(True, alpha=0.3)

plt.suptitle("PatchTST Forecast — Tetuan City Power Consumption (24 h ahead)",
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("patchtst_forecast.png", dpi=150, bbox_inches="tight")
print("Plot saved → patchtst_forecast.png")

# ── 7. SAVE FORECASTS TO CSV ───────────────────────────────────────────
forecasts.to_csv("patchtst_forecasts.csv", index=False)
print("Forecasts saved → patchtst_forecasts.csv")

# ── 8. EVALUATE ────────────────────────────────────────────────────────
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n" + "=" * 60)
print("Evaluating model performance …\n")

metrics = []
for col in TARGET_COLS:
    actual  = Y_test[Y_test["unique_id"] == col]["y"].values
    pred    = forecasts[forecasts["unique_id"] == col]["PatchTST"].values
    n       = min(len(actual), len(pred))
    actual, pred = actual[:n], pred[:n]

    mae  = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = np.mean(np.abs((actual - pred) / (actual + 1e-8))) * 100
    metrics.append([col, mae, rmse, mape])

    print(f"{col}")
    print(f"  MAE  : {mae:.2f}")
    print(f"  RMSE : {rmse:.2f}")
    print(f"  MAPE : {mape:.2f}%\n")

metrics_df = pd.DataFrame(metrics, columns=["series", "MAE", "RMSE", "MAPE"])
print("=== SUMMARY ===")
print(metrics_df.to_string(index=False))
metrics_df.to_csv("patchtst_metrics.csv", index=False)

# ── 9. ONNX EXPORT (via torch.jit.trace — most robust approach) ────────
print("\n" + "=" * 60)
print("ONNX Export …")
os.makedirs(ONNX_DIR, exist_ok=True)

class PatchTSTONNXWrapper(nn.Module):
    """Wraps the trained backbone for ONNX/TorchScript export."""
    def __init__(self, patchtst_lightning):
        super().__init__()
        self.inner = patchtst_lightning

    def forward(self, insample_y: torch.Tensor) -> torch.Tensor:
        # insample_y: [B, T, 1]
        backbone = self.inner.model
        x = insample_y.permute(0, 2, 1)   # [B, 1, T]
        if hasattr(backbone, "revin_layer") and backbone.revin_layer is not None:
            x = backbone.revin_layer(x, mode="norm")
        out = backbone.backbone(x)          # [B, 1, h]
        if hasattr(backbone, "revin_layer") and backbone.revin_layer is not None:
            out = backbone.revin_layer(out, mode="denorm")
        return out.squeeze(1)              # [B, h]

torch_model = nf.models[0]
torch_model.eval()
torch_model.to("cpu")   # export always on CPU for portability

wrapper = PatchTSTONNXWrapper(torch_model)
wrapper.eval()

dummy = torch.randn(1, INPUT_SIZE, 1)
onnx_path = os.path.join(ONNX_DIR, "patchtst_power_forecast.onnx")

# Strategy 1: dynamo (PyTorch ≥ 2.5)
exported = False
torch_ver = tuple(int(x) for x in torch.__version__.split(".")[:2])

if torch_ver >= (2, 5) and hasattr(torch.onnx, "ExportOptions"):
    try:
        print("  Trying dynamo exporter …")
        opts = torch.onnx.ExportOptions(dynamic_shapes=True)
        prog = torch.onnx.dynamo_export(wrapper, dummy, export_options=opts)
        prog.save(onnx_path)
        print(f"  ✓ dynamo export → {onnx_path}")
        exported = True
    except Exception as e:
        print(f"  ✗ dynamo failed: {e}")

# Strategy 2: legacy torch.onnx.export
if not exported:
    try:
        print("  Trying legacy torch.onnx.export …")
        torch.onnx.export(
            wrapper, dummy, onnx_path,
            export_params=True, opset_version=18,
            do_constant_folding=True,
            input_names=["insample_y"], output_names=["forecast"],
            dynamic_axes={"insample_y": {0: "batch"}, "forecast": {0: "batch"}},
            verbose=False,
        )
        print(f"  ✓ legacy ONNX export → {onnx_path}")
        exported = True
    except Exception as e:
        print(f"  ✗ legacy ONNX failed: {e}")

# Strategy 3: TorchScript trace (most robust)
if not exported:
    try:
        print("  Trying torch.jit.trace …")
        traced = torch.jit.trace(wrapper, dummy)
        ts_path = os.path.join(ONNX_DIR, "patchtst_traced.pt")
        torch.jit.save(traced, ts_path)
        print(f"  ✓ TorchScript trace saved → {ts_path}")
        print("    (Load with: model = torch.jit.load('patchtst_traced.pt'))")
    except Exception as e:
        print(f"  ✗ TorchScript trace also failed: {e}")

# State dict fallback (always saved)
pt_path = os.path.join(ONNX_DIR, "patchtst_state_dict.pt")
torch.save(torch_model.state_dict(), pt_path)
print(f"  ✓ PyTorch state dict → {pt_path}")

# Quick ONNX validation
if exported:
    try:
        import onnxruntime as ort
        sess  = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        dummy_np = np.random.randn(2, INPUT_SIZE, 1).astype(np.float32)
        out   = sess.run(None, {"insample_y": dummy_np})
        print(f"  ✓ ONNX runtime validation passed — output shape: {out[0].shape}")
    except ImportError:
        print("  ⚠ onnxruntime not installed; skipping validation.")
    except Exception as e:
        print(f"  ✗ ONNX runtime validation error: {e}")

# ── 10. ERROR DISTRIBUTION PLOT ────────────────────────────────────────
print("\nPlotting error distribution …")
errors = []
for col in TARGET_COLS:
    actual = Y_test[Y_test["unique_id"] == col]["y"].values
    pred   = forecasts[forecasts["unique_id"] == col]["PatchTST"].values
    n      = min(len(actual), len(pred))
    errors.extend(actual[:n] - pred[:n])

plt.figure(figsize=(10, 5))
plt.hist(errors, bins=50, color="steelblue", edgecolor="white")
plt.title("Prediction Error Distribution (Actual − Forecast)")
plt.xlabel("Error"); plt.ylabel("Frequency")
plt.grid(True, alpha=0.3)
plt.savefig("error_distribution.png", dpi=150)
print("Saved → error_distribution.png")

print("\nAll done!")
print(f"  patchtst_forecast.png   — forecast plot")
print(f"  patchtst_forecasts.csv  — forecast table")
print(f"  patchtst_metrics.csv    — MAE / RMSE / MAPE per zone")
print(f"  {ONNX_DIR}/             — ONNX & PyTorch model files")