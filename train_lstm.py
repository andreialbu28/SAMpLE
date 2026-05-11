"""
train_lstm.py  (v2)
-------------------
Train a multi-task LSTM on the DVCOn challenge dataset, export it to ONNX,
and dump a self-contained test set the C++ simulator can read.

Task
----
Given a sliding window of the last N samples (Current, Power, status_at_work),
predict at sample N+1:
    - delta_power  : continuous regression target = power[t] - power[t-1]
                     (ABSOLUTE power is reconstructed at inference time as
                      previous_actual_power + predicted_delta)
    - status       : binary classification (1 = "At Work")

Output directory: lstm_artifacts/

Files produced:
    lstm_model.onnx          ONNX model (float[N,W,F] -> dpower[N,1] + status[N,1])
    lstm_norm_mean.txt       Feature StandardScaler means  (one per line, F lines)
    lstm_norm_std.txt        Feature StandardScaler stds   (one per line, F lines)
    lstm_target_mean.txt     Δpower scaler mean   (single value)
    lstm_target_std.txt      Δpower scaler std    (single value)
    lstm_target_kind.txt     Literal string: "delta_power" or "absolute_power"
                              (the C++ side reads this to know whether to
                               add prev_power back at inference time)
    lstm_pos_weight.txt      BCE pos_weight used during training (single value)
    test_set.csv             Held-out rows: F raw features + power_W + status_at_work
    lstm_metrics.txt         Evaluation report (Torch + ONNX Runtime parity)

What changed vs. v1
-------------------
[Tier 1] Block-shuffle stratified split (REPLACES contiguous chronological
         70/15/15). The dataset is cut into BLOCK_SIZE-sample contiguous
         blocks; blocks are shuffled deterministically and assigned to
         train/val/test by ratio. We force each partition to contain BOTH
         positives and negatives (status balance) by reshuffling block
         assignments if needed. Windows are built INSIDE each block, never
         crossing block boundaries.

[Tier 2a] Δpower target. The model predicts power[t]-power[t-1] (zero-mean,
          stationary residual) instead of power[t] (which has tiny variance
          around a large mean). The Python eval reconstructs absolute power
          by adding the previous ground-truth power; the C++ side mirrors
          this by adding the previous *observed* power from the data
          stream.

[Tier 2b] Dropped voltage_V from features. Constant 5V => zero information.
          F goes from 4 to 3. power_W is now feature index 1.

[Tier 2c] pos_weight in BCEWithLogitsLoss. Status class is ~93.5% positive;
          without weighting the model collapses to "always predict 1".
          pos_weight = n_negative / n_positive.

[Tier 3]  Early-stop / best-state selection on power MAE in Watts (not the
          combined scaled loss). The combined loss is dominated by status
          late in training; we want to keep the checkpoint that was best
          for power.
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_RAW_CSV = "/home/andrei28/FDL2026/datasets/DVCOn_challenge_dataset.csv"
OUTPUT_DIR      = Path("lstm_artifacts")
OUTPUT_DIR.mkdir(exist_ok=True)

# Feature order — must match kFeatureCols in main.cpp and kNumFeatures in
# feature_vector.h exactly.
#
# IMPORTANT: power_W is at index 1. The C++ estimator uses this index to
# read back "the most recent observed power" when reconstructing absolute
# power from a delta prediction. If you reorder this list you MUST update
# kPowerFeatureIndex in main.cpp.
FEATURE_COLS = [
    "current_A",
    "power_W",          # index 1 -- C++ side relies on this
    "status_at_work",
]
POWER_COL_INDEX  = 1   # index of power_W within FEATURE_COLS

TARGET_POWER_COL  = "power_W"
TARGET_STATUS_COL = "status_at_work"

# Hyperparameters
WINDOW_SIZE      = 32
HIDDEN_SIZE      = 64
NUM_LAYERS       = 1
DROPOUT          = 0.0
BATCH_SIZE       = 128
EPOCHS           = 40        # ceiling — early-stop usually triggers earlier
PATIENCE         = 8         # epochs without power-MAE improvement
LEARNING_RATE    = 1e-3
POWER_LOSS_W     = 1.0
STATUS_LOSS_W    = 0.5

# Block-shuffle split
BLOCK_SIZE       = 160       # ~5x WINDOW_SIZE -- contiguous neighbourhood
TRAIN_FRAC       = 0.70
VAL_FRAC         = 0.15
TEST_FRAC        = 0.15      # = 1 - TRAIN_FRAC - VAL_FRAC

SEED             = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Raw CSV -> tidy DataFrame
# ---------------------------------------------------------------------------
def load_raw_csv(path: str) -> pd.DataFrame:
    """
    The DVCOn CSV has these annoyances:
      - decimal comma inside double-quoted fields ("2,18E-01")
      - several trailing empty columns and stray quote characters per row
      - column header for current contains a literal trailing space and is
        wrapped in quotes
      - the Status column has 6 distinct values:
            "At Work (In the Office)"
            "At Work (In the Office) Bluetooth"
            "At Work (Not in the office)"
            "At Work (Not in the office) Bluetooth"
            "Not at Work"
            "Not at Work Bluetooth"
        We collapse to a binary label: 1 = device is "at work" in any
        sub-mode, 0 = otherwise.
    """
    if not os.path.exists(path):
        sys.exit(f"ERROR: cannot find raw CSV at {path}")

    print(f"[load] reading raw CSV: {path}")
    df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    df.columns = [c.strip().strip('"') for c in df.columns]

    def _find(col_substr):
        for c in df.columns:
            if col_substr.lower() in c.lower():
                return c
        sys.exit(f"ERROR: cannot find column matching '{col_substr}' in {df.columns.tolist()}")

    col_t = _find("timing")
    col_v = _find("voltage")
    col_i = _find("current")
    col_p = _find("power")
    col_s = _find("status")

    df = df[[col_t, col_v, col_i, col_p, col_s]].copy()
    df.columns = ["timing", "voltage_V", "current_A", "power_W", "status"]

    df = df.dropna(subset=["voltage_V", "current_A", "power_W", "status"])

    def to_float(x):
        if isinstance(x, (int, float, np.floating, np.integer)):
            return float(x)
        s = str(x).strip().strip('"').replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return np.nan

    for c in ("voltage_V", "current_A", "power_W"):
        df[c] = df[c].map(to_float)
    df = df.dropna(subset=["voltage_V", "current_A", "power_W"]).reset_index(drop=True)

    # Status -> binary float. Test "not at work" first, since "at work"
    # appears as a substring inside "not at work".
    status_norm    = df["status"].astype(str).str.strip().str.lower()
    is_not_at_work = status_norm.str.startswith("not at work")
    is_at_work     = status_norm.str.startswith("at work") & ~is_not_at_work
    df["status_at_work"] = is_at_work.astype(np.float32)

    unmatched = ~(is_at_work | is_not_at_work)
    if unmatched.any():
        unexpected = set(status_norm[unmatched].unique())
        print(f"[load] WARNING: {int(unmatched.sum())} rows with unexpected Status "
              f"values (treated as Not at Work): {unexpected}")

    print(f"[load] status breakdown:")
    print(df["status"].astype(str).str.strip().value_counts().to_string())
    print(f"[load] rows after cleanup : {len(df)}")
    print(f"[load] status_at_work mean: {df['status_at_work'].mean():.3f} "
          f"({int(df['status_at_work'].sum())} positives)")
    print(f"[load] power_W stats      : "
          f"min={df['power_W'].min():.4f} max={df['power_W'].max():.4f} "
          f"mean={df['power_W'].mean():.4f}")

    # voltage_V intentionally NOT included in the returned columns: it is
    # constant 5V on this dataset, contributes zero information.
    return df[["timing"] + FEATURE_COLS]


# ---------------------------------------------------------------------------
# Block-shuffle stratified split
# ---------------------------------------------------------------------------
def block_shuffle_split(n: int,
                        block_size: int,
                        ys: np.ndarray,
                        train_frac: float,
                        val_frac: float,
                        test_frac: float,
                        seed: int):
    """
    Cut [0, n) into B = ceil(n / block_size) contiguous blocks.
    Shuffle the blocks, then assign them to train/val/test by ratio.
    Reshuffle until every partition has at least one positive AND one
    negative status sample (otherwise the BCE eval is meaningless).
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9, \
        "fractions must sum to 1.0"

    starts = list(range(0, n, block_size))
    blocks = [(s, min(s + block_size, n)) for s in starts]

    n_blocks = len(blocks)
    n_train  = int(round(train_frac * n_blocks))
    n_val    = int(round(val_frac   * n_blocks))
    n_test   = n_blocks - n_train - n_val

    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError(
            f"too few blocks ({n_blocks}) for the requested fractions; "
            "reduce BLOCK_SIZE or check dataset length")

    print(f"[split] {n_blocks} blocks of up to {block_size} samples "
          f"(train={n_train} val={n_val} test={n_test})")

    rng = np.random.RandomState(seed)
    MAX_TRIES = 50
    for attempt in range(1, MAX_TRIES + 1):
        order = rng.permutation(n_blocks)
        tr = [blocks[i] for i in order[:n_train]]
        va = [blocks[i] for i in order[n_train:n_train + n_val]]
        te = [blocks[i] for i in order[n_train + n_val:]]

        def has_both_classes(part):
            mask = np.zeros(n, dtype=bool)
            for s, e in part: mask[s:e] = True
            ys_p = ys[mask]
            return ys_p.min() == 0.0 and ys_p.max() == 1.0

        if has_both_classes(tr) and has_both_classes(va) and has_both_classes(te):
            print(f"[split] status-balanced split found on attempt {attempt}")
            return tr, va, te

    raise RuntimeError(
        "could not find a status-balanced block-shuffle split after "
        f"{MAX_TRIES} attempts — dataset is too imbalanced for the "
        "current BLOCK_SIZE / fractions")


def make_windows_with_prev(blocks,
                           X: np.ndarray,
                           dyp_scaled: np.ndarray,
                           ys: np.ndarray,
                           prev_p_abs: np.ndarray,
                           window: int):
    """
    Build sliding windows INSIDE each block independently. A window
    covers samples [i, i+window); its targets are at row [i+window].
    Windows never straddle a block boundary, so no leakage occurs
    between train/val/test blocks even if blocks are interleaved on the
    timeline.

    Returns
    -------
    Xw      shape (M, window, F)        scaled features
    ypw     shape (M,)                  scaled Δpower target at i+window
    ysw     shape (M,)                  status         target at i+window
    prev_w  shape (M,)                  ABSOLUTE power at i+window-1
                                        (= "previous actual power"; used
                                         to reconstruct absolute power at
                                         eval time on the Python side)
    """
    cX, cyp, cys, cprev = [], [], [], []
    for s, e in blocks:
        if (e - s) <= window:
            continue
        for i in range(s, e - window):
            cX.append   (X         [i:i + window])
            cyp.append  (dyp_scaled[i + window])
            cys.append  (ys        [i + window])
            cprev.append(prev_p_abs[i + window])
    if not cX:
        raise ValueError("no windows produced — check block_size vs window_size")
    return (np.stack(cX).astype(np.float32),
            np.array(cyp ).astype(np.float32),
            np.array(cys ).astype(np.float32),
            np.array(cprev).astype(np.float32))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class LSTMMultiTask(nn.Module):
    """
    Single-direction LSTM with two heads:
        dpower_head  : Linear(hidden, 1)  -> regression on scaled Δpower
        status_head  : Linear(hidden, 1)  -> logit (BCEWithLogits during train)

    forward() returns (dpower_scaled, status_logit) IN THIS ORDER.
    The C++ side reads outputs[0] = Δpower (scaled), outputs[1] = status logit.
    """
    def __init__(self, n_features, hidden=HIDDEN_SIZE, layers=NUM_LAYERS,
                 dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dpower_head = nn.Linear(hidden, 1)
        self.status_head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _   = self.lstm(x)        # (B, W, H)
        h_last   = out[:, -1, :]       # (B, H)
        dpower   = self.dpower_head(h_last)
        status   = self.status_head(h_last)
        return dpower, status


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def run_epoch(model, loader, opt, dev,
              power_loss_fn, status_loss_fn,
              wp, ws, train: bool):
    model.train(train)
    total, total_p, total_s, n = 0.0, 0.0, 0.0, 0
    for xb, ypb, ysb in loader:
        xb, ypb, ysb = xb.to(dev), ypb.to(dev), ysb.to(dev)
        with torch.set_grad_enabled(train):
            p_pred, s_logit = model(xb)
            loss_p = power_loss_fn (p_pred.squeeze(-1), ypb)
            loss_s = status_loss_fn(s_logit.squeeze(-1), ysb)
            loss   = wp * loss_p + ws * loss_s
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        bsz = xb.size(0)
        total   += loss.item()   * bsz
        total_p += loss_p.item() * bsz
        total_s += loss_s.item() * bsz
        n       += bsz
    return total / n, total_p / n, total_s / n


def eval_power_mae_W(model, loader, dev, scaler_y, prev_p_array):
    """
    Run the model over `loader` (must be shuffle=False) and compute MAE
    in Watts, reconstructing absolute power as prev_actual_power + Δpred.

    `prev_p_array` is the per-window prev-power array aligned 1:1 with the
    loader's *unshuffled* sample ordering.
    """
    model.eval()
    abs_pred, abs_truth = [], []
    idx = 0
    with torch.no_grad():
        for xb, ypb, _ in loader:
            xb = xb.to(dev)
            dpred_s, _ = model(xb)
            dpred_s = dpred_s.squeeze(-1).cpu().numpy()
            dpred   = scaler_y.inverse_transform(dpred_s.reshape(-1, 1)).ravel()
            dtrue   = scaler_y.inverse_transform(
                          ypb.numpy().reshape(-1, 1)).ravel()
            n_b = len(dpred)
            prev_p = prev_p_array[idx:idx + n_b]
            idx += n_b
            abs_pred .append(prev_p + dpred)
            abs_truth.append(prev_p + dtrue)
    return float(mean_absolute_error(np.concatenate(abs_truth),
                                     np.concatenate(abs_pred)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("Multi-task LSTM (Δpower + status) training + ONNX export  [v2]")
    print("=" * 72)

    df = load_raw_csv(DEFAULT_RAW_CSV)
    df.to_csv(OUTPUT_DIR / "tidy_dataset.csv", index=False)

    X_all  = df[FEATURE_COLS]    .values.astype(np.float64)
    p_all  = df[TARGET_POWER_COL].values.astype(np.float64)
    ys_all = df[TARGET_STATUS_COL].values.astype(np.float64)
    n_total = len(X_all)
    print(f"[data] total samples = {n_total}, features = {len(FEATURE_COLS)}")

    # Δpower at index t = P[t] - P[t-1]; dp_all[0] is undefined (set to 0
    # but never used because windowing always targets index >= window).
    dp_all = np.zeros_like(p_all)
    dp_all[1:] = p_all[1:] - p_all[:-1]
    print(f"[data] Δpower stats (skipping idx 0): "
          f"mean={dp_all[1:].mean():.6f} std={dp_all[1:].std():.6f} "
          f"min={dp_all[1:].min():.4f} max={dp_all[1:].max():.4f}")

    # prev_p_all[t] = P[t-1], the absolute power BEFORE the prediction at t.
    prev_p_all = np.zeros_like(p_all)
    prev_p_all[1:] = p_all[:-1]

    # Block-shuffle stratified split
    train_blk, val_blk, test_blk = block_shuffle_split(
        n_total, BLOCK_SIZE, ys_all,
        TRAIN_FRAC, VAL_FRAC, TEST_FRAC, SEED)

    def mask_from_blocks(blocks):
        m = np.zeros(n_total, dtype=bool)
        for s, e in blocks: m[s:e] = True
        return m

    m_tr = mask_from_blocks(train_blk)
    m_va = mask_from_blocks(val_blk)
    m_te = mask_from_blocks(test_blk)

    print(f"[split] samples  : train={int(m_tr.sum())}  "
          f"val={int(m_va.sum())}  test={int(m_te.sum())}")
    print(f"[split] status %+: train={ys_all[m_tr].mean():.3f}  "
          f"val={ys_all[m_va].mean():.3f}  test={ys_all[m_te].mean():.3f}")
    print(f"[split] power μ  : train={p_all[m_tr].mean():.4f}  "
          f"val={p_all[m_va].mean():.4f}  test={p_all[m_te].mean():.4f}")

    # Scalers fit on TRAIN samples only
    scaler_X = StandardScaler().fit(X_all[m_tr])
    train_idx = np.where(m_tr)[0]
    train_dp  = dp_all[train_idx[train_idx > 0]]   # exclude undefined idx 0
    scaler_y  = StandardScaler().fit(train_dp.reshape(-1, 1))

    Xs   = scaler_X.transform(X_all)
    dp_s = scaler_y.transform(dp_all.reshape(-1, 1)).ravel()

    np.savetxt(OUTPUT_DIR / "lstm_norm_mean.txt",   scaler_X.mean_)
    np.savetxt(OUTPUT_DIR / "lstm_norm_std.txt",    scaler_X.scale_)
    np.savetxt(OUTPUT_DIR / "lstm_target_mean.txt", [scaler_y.mean_[0]])
    np.savetxt(OUTPUT_DIR / "lstm_target_std.txt",  [scaler_y.scale_[0]])
    with open(OUTPUT_DIR / "lstm_target_kind.txt", "w") as fh:
        fh.write("delta_power\n")

    # Windowing per partition
    Xtr_w, ytr_dp, ytr_s, prev_tr = make_windows_with_prev(
        train_blk, Xs, dp_s, ys_all, prev_p_all, WINDOW_SIZE)
    Xva_w, yva_dp, yva_s, prev_va = make_windows_with_prev(
        val_blk,   Xs, dp_s, ys_all, prev_p_all, WINDOW_SIZE)
    Xte_w, yte_dp, yte_s, prev_te = make_windows_with_prev(
        test_blk,  Xs, dp_s, ys_all, prev_p_all, WINDOW_SIZE)

    print(f"[window] W={WINDOW_SIZE}  train_w={len(Xtr_w)}  "
          f"val_w={len(Xva_w)}  test_w={len(Xte_w)}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {dev}")

    def mkloader(X, yp, ys, shuffle):
        ds = TensorDataset(
            torch.from_numpy(X) .float(),
            torch.from_numpy(yp).float(),
            torch.from_numpy(ys).float(),
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    dl_tr = mkloader(Xtr_w, ytr_dp, ytr_s, shuffle=True)
    dl_va = mkloader(Xva_w, yva_dp, yva_s, shuffle=False)   # for MAE-W eval
    dl_te = mkloader(Xte_w, yte_dp, yte_s, shuffle=False)

    model = LSTMMultiTask(len(FEATURE_COLS)).to(dev)
    print(f"[model] {model}")
    print(f"[model] params = {sum(p.numel() for p in model.parameters())}")

    # Class-balanced BCE: pos_weight = N_neg / N_pos. With ~93.5% positives
    # this is ~0.069, which downweights the loss on positives so the model
    # is forced to actually learn the negative class.
    n_pos = float(ytr_s.sum())
    n_neg = float(len(ytr_s) - n_pos)
    pos_w = n_neg / max(n_pos, 1.0)
    print(f"[loss] BCE pos_weight = {pos_w:.4f}  "
          f"(train pos={int(n_pos)}, neg={int(n_neg)})")
    np.savetxt(OUTPUT_DIR / "lstm_pos_weight.txt", [pos_w])

    power_loss_fn  = nn.MSELoss()
    status_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_w], device=dev))
    opt            = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_mae_W, best_state, epochs_since_best = float("inf"), None, 0

    print(f"[train] starting (epochs<= {EPOCHS}, patience={PATIENCE})")
    t0 = time.time()
    final_ep = 0
    for ep in range(1, EPOCHS + 1):
        final_ep = ep
        tr, tr_p, tr_s = run_epoch(model, dl_tr, opt, dev,
                                   power_loss_fn, status_loss_fn,
                                   POWER_LOSS_W, STATUS_LOSS_W, train=True)
        va, va_p, va_s = run_epoch(model, dl_va, None, dev,
                                   power_loss_fn, status_loss_fn,
                                   POWER_LOSS_W, STATUS_LOSS_W, train=False)
        val_mae_W = eval_power_mae_W(model, dl_va, dev, scaler_y, prev_va)
        print(f"  ep {ep:02d}  train={tr:.4f} (p={tr_p:.4f} s={tr_s:.4f})  "
              f"val={va:.4f} (p={va_p:.4f} s={va_s:.4f})  "
              f"val_MAE={val_mae_W:.4f} W")

        if val_mae_W < best_mae_W - 1e-7:
            best_mae_W = val_mae_W
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE:
                print(f"[train] early-stop at epoch {ep}: "
                      f"no val_MAE improvement for {PATIENCE} epochs")
                break

    dt = time.time() - t0
    print(f"[train] done in {dt:.1f} s  best_val_MAE={best_mae_W:.4f} W")
    if best_state is not None:
        model.load_state_dict(best_state)

    # Test-set evaluation in absolute Watts
    model.eval()
    with torch.no_grad():
        Xte_t = torch.from_numpy(Xte_w).float().to(dev)
        dp_pred_s, s_logit = model(Xte_t)
        dp_pred_s = dp_pred_s.squeeze(-1).cpu().numpy()
        s_prob    = torch.sigmoid(s_logit).squeeze(-1).cpu().numpy()

    dp_pred = scaler_y.inverse_transform(dp_pred_s.reshape(-1, 1)).ravel()
    dp_true = scaler_y.inverse_transform(yte_dp   .reshape(-1, 1)).ravel()

    p_pred  = prev_te + dp_pred
    p_true  = prev_te + dp_true
    s_pred  = (s_prob >= 0.5).astype(np.float32)

    mae   = mean_absolute_error(p_true, p_pred)
    rmse  = float(np.sqrt(mean_squared_error(p_true, p_pred)))
    r2    = r2_score(p_true, p_pred)
    acc   = accuracy_score(yte_s, s_pred)
    f1    = f1_score(yte_s, s_pred, zero_division=0)
    prec  = precision_score(yte_s, s_pred, zero_division=0)
    rec   = recall_score(yte_s, s_pred, zero_division=0)

    p_naive = prev_te
    mae_baseline = mean_absolute_error(p_true, p_naive)

    print("\n[eval-torch test]")
    print(f"  power : MAE={mae:.4f} W  RMSE={rmse:.4f} W  R²={r2:.4f}")
    print(f"          baseline (P[t]=P[t-1]) MAE = {mae_baseline:.4f} W")
    print(f"  status: acc={acc:.4f}  P={prec:.4f} R={rec:.4f} F1={f1:.4f}  "
          f"(positives={int(yte_s.sum())}/{len(yte_s)})")

    # ONNX export (opset 17 — matches torch.onnx default and avoids the
    # opset-13 down-conversion failure on the Shape op)
    print("\n[export] converting to ONNX")
    onnx_path = OUTPUT_DIR / "lstm_model.onnx"
    dummy = torch.randn(1, WINDOW_SIZE, len(FEATURE_COLS), device=dev)
    model_cpu = model.cpu().eval()
    dummy_cpu = dummy.cpu()
    torch.onnx.export(
        model_cpu, dummy_cpu, str(onnx_path),
        input_names  = ["input"],
        output_names = ["dpower_out", "status_logit"],
        dynamic_axes = {
            "input"        : {0: "batch"},
            "dpower_out"   : {0: "batch"},
            "status_logit" : {0: "batch"},
        },
        opset_version = 17,
        do_constant_folding = True,
    )
    print(f"[export] saved -> {onnx_path}")

    # ORT parity
    print("\n[eval-onnx] running ORT on full test set...")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path),
                                providers=["CPUExecutionProvider"])
    iname  = sess.get_inputs ()[0].name
    onames = [o.name for o in sess.get_outputs()]
    print(f"[eval-onnx] input name : '{iname}'  output names: {onames}")

    ort_outs = sess.run(None, {iname: Xte_w.astype(np.float32)})
    ort_dp_s = ort_outs[0].ravel()
    ort_s_l  = ort_outs[1].ravel()

    max_dp_scaled = float(np.max(np.abs(dp_pred_s - ort_dp_s)))
    max_dlg       = float(np.max(np.abs(s_logit.detach().cpu().numpy().ravel() - ort_s_l)))
    print(f"  [ORT vs torch] max |Δ Δp_scaled| = {max_dp_scaled:.6f}")
    print(f"  [ORT vs torch] max |Δ logit    | = {max_dlg:.6f}")
    if max_dp_scaled > 1e-3 or max_dlg > 1e-3:
        print("  WARNING: torch and ORT diverge — investigate the export.")
    else:
        print("  OK torch and ORT agree.")

    # Test set CSV: dump test-block rows in CHRONOLOGICAL order so the
    # C++ simulator sees a continuous stream within blocks (Δpower
    # reconstruction depends on continuity of P[t-1]).
    test_idx_sorted = np.sort(np.where(m_te)[0])
    test_df = pd.DataFrame(X_all[test_idx_sorted], columns=FEATURE_COLS)
    test_df[TARGET_POWER_COL]  = p_all[test_idx_sorted]
    test_df[TARGET_STATUS_COL] = ys_all[test_idx_sorted].astype(np.int32)
    test_df = test_df.loc[:, ~test_df.columns.duplicated(keep="last")]

    test_csv = OUTPUT_DIR / "test_set.csv"
    test_df.to_csv(test_csv, index=False)
    print(f"\n[csv] test set written -> {test_csv}  ({len(test_df)} rows, chronological)")
    print(f"[csv] columns: {list(test_df.columns)}")

    # Metrics
    with open(OUTPUT_DIR / "lstm_metrics.txt", "w") as fh:
        fh.write(f"window_size                  : {WINDOW_SIZE}\n")
        fh.write(f"hidden_size                  : {HIDDEN_SIZE}\n")
        fh.write(f"feature_cols                 : {FEATURE_COLS}\n")
        fh.write(f"power_feature_index          : {POWER_COL_INDEX}\n")
        fh.write(f"target_kind                  : delta_power\n")
        fh.write(f"block_size                   : {BLOCK_SIZE}\n")
        fh.write(f"bce_pos_weight               : {pos_w:.6f}\n")
        fh.write(f"epochs_actual_until_stop     : {final_ep}\n")
        fh.write(f"best_val_power_MAE_W         : {best_mae_W:.6f}\n")
        fh.write(f"torch_test_power_MAE_W       : {mae:.6f}\n")
        fh.write(f"torch_test_power_RMSE_W      : {rmse:.6f}\n")
        fh.write(f"torch_test_power_R2          : {r2:.6f}\n")
        fh.write(f"baseline_test_power_MAE_W    : {mae_baseline:.6f}\n")
        fh.write(f"torch_test_status_accuracy   : {acc:.6f}\n")
        fh.write(f"torch_test_status_precision  : {prec:.6f}\n")
        fh.write(f"torch_test_status_recall     : {rec:.6f}\n")
        fh.write(f"torch_test_status_F1         : {f1:.6f}\n")
        fh.write(f"ort_vs_torch_max_dpScaled    : {max_dp_scaled:.6f}\n")
        fh.write(f"ort_vs_torch_max_dLogit      : {max_dlg:.6f}\n")
        fh.write(f"training_time_sec            : {dt:.1f}\n")

    # Plot
    n_plot = min(600, len(p_true))
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    ax[0].plot(p_true[:n_plot], label="actual",    linewidth=0.9)
    ax[0].plot(p_pred[:n_plot], label="predicted", linewidth=0.9)
    ax[0].plot(p_naive[:n_plot], label="P[t-1] baseline",
               linewidth=0.6, alpha=0.6, linestyle="--")
    ax[0].set_ylabel("Power [W]")
    ax[0].set_title(f"LSTM Δpower test — MAE={mae:.4f} W (baseline={mae_baseline:.4f}), "
                    f"R²={r2:.3f} | status acc={acc:.3f}, F1={f1:.3f}")
    ax[0].legend()
    ax[1].plot(yte_s[:n_plot], label="status truth", drawstyle="steps-post")
    ax[1].plot(s_pred[:n_plot], label="status pred",  drawstyle="steps-post",
               alpha=0.7)
    ax[1].set_xlabel("test window")
    ax[1].set_ylabel("status")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lstm_predictions.png", dpi=150)
    plt.close()

    print("\n[done] all artifacts in:", OUTPUT_DIR.resolve())
    print(
        "\n[next] Update C++ side:\n"
        f"  feature_vector.h   : kNumFeatures = {len(FEATURE_COLS)}\n"
        f"  main.cpp           : kFeatureCols = " + "{\n"
        + "".join(f'      "{c}",\n' for c in FEATURE_COLS) + "  }\n"
        f"  main.cpp           : kPowerFeatureIndex = {POWER_COL_INDEX}\n"
        f"  main.cpp           : kWindowSize = {WINDOW_SIZE}\n"
    )


if __name__ == "__main__":
    main()