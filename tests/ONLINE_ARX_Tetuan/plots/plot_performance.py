#!/usr/bin/env python3
"""
plot_performance.py
───────────────────
Visualise the output of the FDL2026 SystemC-AMS ML testbench.

Handles all three model backends automatically:
  • ARX-RLS  (arx_predictions.csv  + convergence_log.csv + theta_log.csv)
  • RF        (rf_predictions.csv)
  • LSTM      (lstm_predictions.csv)

Usage — minimal:
  python scripts/plot_performance.py --pred arx_predictions.csv

Usage — full ARX debug:
  python scripts/plot_performance.py \
      --pred        arx_predictions.csv   \
      --conv-log    convergence_log.csv   \
      --theta-log   theta_log.csv         \
      --model-name  "ARX-RLS (na=2 nb=1 λ=0.99)" \
      --out-dir     plots/

Usage — compare two models side by side:
  python scripts/plot_performance.py \
      --pred        arx_predictions.csv  \
      --pred2       rf_predictions.csv   \
      --label       "ARX-RLS"            \
      --label2      "Random Forest"      \
      --out-dir     plots/

Requirements:
  pip install pandas matplotlib numpy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

matplotlib.rcParams.update({
    "figure.dpi":        130,
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "legend.fontsize":   9,
    "lines.linewidth":   1.2,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

PERIOD_SEC = 600          # TDF tick period (10 min)
W_TO_KW    = 1e-3        # Watts → kW for y-axes


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def kw_fmt(x, _):
    return f"{x*W_TO_KW:.1f}"

def pct_of_mean(values, mean):
    return values / mean * 100


def load_predictions(path: str) -> pd.DataFrame:
    """Load a predictions CSV, filter to 'new' ticks only."""
    df = pd.read_csv(path)

    # Keep only fresh predictions (exclude warm-up / post-data / repeated)
    new = df[df["tick_type"] == "new"].copy().reset_index(drop=True)

    if len(new) == 0:
        print(f"  WARNING: no 'new' rows found in {path}; plotting all rows.")
        new = df.copy()

    # Derived columns
    new["t_hours"] = new["t_sec"] / 3600.0
    new["t_days"]  = new["t_sec"] / 86400.0
    new["sample"]  = np.arange(1, len(new) + 1)

    # Cumulative MAE
    new["cumulative_mae"] = new["abs_error_W"].expanding().mean()

    # Rolling MAE (100-sample window)
    new["rolling_mae_100"] = (
        new["abs_error_W"].rolling(100, min_periods=1).mean()
    )

    return new


def compute_metrics(df: pd.DataFrame) -> dict:
    e   = df["abs_error_W"]
    y   = df["actual_W"]
    p   = df["predicted_W"]
    n   = len(df)
    mae = e.mean()
    rmse= np.sqrt((e**2).mean())
    ss_res = ((y - p)**2).sum()
    ss_tot = ((y - y.mean())**2).sum()
    r2  = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return dict(n=n, mae=mae, rmse=rmse, r2=r2, mean_truth=y.mean())


def metrics_text(m: dict, label: str) -> str:
    return (
        f"{label}\n"
        f"n={m['n']:,}  MAE={m['mae']/1e3:.2f} kW  "
        f"RMSE={m['rmse']/1e3:.2f} kW  R²={m['r2']:.4f}"
    )


def save_or_show(fig, out_dir: Path, filename: str):
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / filename
        fig.savefig(p, bbox_inches="tight")
        print(f"  saved → {p}")
        plt.close(fig)
    else:
        plt.tight_layout()
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Predictions vs ground truth overview
# ─────────────────────────────────────────────────────────────────────────────

def plot_overview(df1, m1, label1,
                  df2=None, m2=None, label2=None,
                  out_dir=None, model_name=""):
    """Time series of predicted vs actual + absolute error."""

    has2 = df2 is not None
    fig, axes = plt.subplots(3 if has2 else 2, 1,
                             figsize=(14, 10 if has2 else 7),
                             sharex=False)
    fig.suptitle(
        f"{'Model comparison — ' if has2 else ''}"
        f"Predicted vs Actual Power  |  {model_name}",
        fontweight="bold", y=1.01
    )

    # ── Prediction vs truth ──────────────────────────────────────────────────
    ax = axes[0]
    x = df1["sample"]
    ax.plot(x, df1["actual_W"] * W_TO_KW,
            color="#555555", lw=0.8, alpha=0.7, label="Ground truth")
    ax.plot(x, df1["predicted_W"] * W_TO_KW,
            color="#E8593C", lw=0.9, alpha=0.85, label=label1)
    if has2:
        ax.plot(df2["sample"], df2["predicted_W"] * W_TO_KW,
                color="#3B8BD4", lw=0.9, alpha=0.85, label=label2)
    ax.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax.set_ylabel("Power (kW)")
    ax.set_title("Full time series")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.text(0.01, 0.97, metrics_text(m1, label1),
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    if has2:
        ax.text(0.01, 0.82, metrics_text(m2, label2),
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="#DDE8F5", alpha=0.9))

    # ── Zoom: first 500 samples ──────────────────────────────────────────────
    ax2 = axes[1]
    zoom = 500
    z1 = df1.head(zoom)
    ax2.plot(z1["sample"], z1["actual_W"] * W_TO_KW,
             color="#555555", lw=0.9, alpha=0.75, label="Ground truth")
    ax2.plot(z1["sample"], z1["predicted_W"] * W_TO_KW,
             color="#E8593C", lw=1.0, label=label1)
    if has2:
        z2 = df2.head(zoom)
        ax2.plot(z2["sample"], z2["predicted_W"] * W_TO_KW,
                 color="#3B8BD4", lw=1.0, label=label2)
    ax2.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax2.set_ylabel("Power (kW)")
    ax2.set_xlabel("Sample index")
    ax2.set_title(f"Zoom — first {zoom} samples  (cold-start region for ARX)")
    ax2.legend(loc="upper right", framealpha=0.9)

    # ── Absolute error (third panel, only if comparing) ──────────────────────
    if has2:
        ax3 = axes[2]
        ax3.plot(df1["sample"], df1["abs_error_W"] * W_TO_KW,
                 color="#E8593C", lw=0.7, alpha=0.6, label=label1)
        ax3.plot(df2["sample"], df2["abs_error_W"] * W_TO_KW,
                 color="#3B8BD4", lw=0.7, alpha=0.6, label=label2)
        ax3.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
        ax3.set_ylabel("|Error| (kW)")
        ax3.set_xlabel("Sample index")
        ax3.set_title("Absolute error per sample")
        ax3.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    save_or_show(fig, out_dir, "01_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Error distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_error_distribution(df1, m1, label1,
                            df2=None, m2=None, label2=None,
                            out_dir=None):
    has2 = df2 is not None
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Error distribution", fontweight="bold")

    # ── Histogram ───────────────────────────────────────────────────────────
    ax = axes[0]
    kw1 = df1["abs_error_W"] * W_TO_KW
    ax.hist(kw1, bins=60, alpha=0.65, color="#E8593C",
            label=f"{label1}  MAE={m1['mae']*W_TO_KW:.2f} kW", density=True)
    if has2:
        kw2 = df2["abs_error_W"] * W_TO_KW
        ax.hist(kw2, bins=60, alpha=0.55, color="#3B8BD4",
                label=f"{label2}  MAE={m2['mae']*W_TO_KW:.2f} kW", density=True)
    ax.set_xlabel("|Error| (kW)")
    ax.set_ylabel("Density")
    ax.set_title("Absolute error histogram")
    ax.legend()

    # ── Scatter: predicted vs actual ────────────────────────────────────────
    ax2 = axes[1]
    # Down-sample for speed
    idx = np.random.choice(len(df1), min(2000, len(df1)), replace=False)
    ax2.scatter(df1["actual_W"].iloc[idx] * W_TO_KW,
                df1["predicted_W"].iloc[idx] * W_TO_KW,
                s=4, alpha=0.3, color="#E8593C", label=label1)
    if has2:
        idx2 = np.random.choice(len(df2), min(2000, len(df2)), replace=False)
        ax2.scatter(df2["actual_W"].iloc[idx2] * W_TO_KW,
                    df2["predicted_W"].iloc[idx2] * W_TO_KW,
                    s=4, alpha=0.3, color="#3B8BD4", label=label2)

    # Perfect prediction line
    all_vals = df1["actual_W"]
    if has2:
        all_vals = pd.concat([all_vals, df2["actual_W"]])
    lo, hi = all_vals.min() * W_TO_KW, all_vals.max() * W_TO_KW
    ax2.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="Perfect")
    ax2.set_xlabel("Actual (kW)")
    ax2.set_ylabel("Predicted (kW)")
    ax2.set_title(f"Predicted vs actual  (R²={m1['r2']:.4f})")
    ax2.legend(markerscale=3)

    fig.tight_layout()
    save_or_show(fig, out_dir, "02_error_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Convergence curves (predictions CSV only)
# ─────────────────────────────────────────────────────────────────────────────

def plot_convergence(df1, label1,
                     df2=None, label2=None,
                     out_dir=None):
    has2 = df2 is not None
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.suptitle("MAE convergence over simulation time", fontweight="bold")

    # ── Rolling MAE (100 samples) ────────────────────────────────────────────
    ax = axes[0]
    ax.plot(df1["sample"], df1["rolling_mae_100"] * W_TO_KW,
            color="#E8593C", lw=1.2, label=f"{label1} — rolling MAE (100 smp)")
    if has2:
        ax.plot(df2["sample"], df2["rolling_mae_100"] * W_TO_KW,
                color="#3B8BD4", lw=1.2,
                label=f"{label2} — rolling MAE (100 smp)")
    ax.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax.set_ylabel("Rolling MAE (kW)")
    ax.set_title("Rolling MAE — 100-sample window")
    ax.legend()
    ax.set_ylim(bottom=0)

    # ── Cumulative MAE ───────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(df1["sample"], df1["cumulative_mae"] * W_TO_KW,
             color="#E8593C", lw=1.2, label=f"{label1} — cumulative MAE")
    if has2:
        ax2.plot(df2["sample"], df2["cumulative_mae"] * W_TO_KW,
                 color="#3B8BD4", lw=1.2,
                 label=f"{label2} — cumulative MAE")
    ax2.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax2.set_ylabel("Cumulative MAE (kW)")
    ax2.set_xlabel("Sample index")
    ax2.set_title("Cumulative MAE (running average from sample 1)")
    ax2.legend()
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    save_or_show(fig, out_dir, "03_convergence.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — ARX convergence log (convergence_log.csv)
# ─────────────────────────────────────────────────────────────────────────────

def plot_arx_convergence_log(conv_path: str, label: str, out_dir=None):
    df = pd.read_csv(conv_path)
    # Expected columns: update_idx, innovation_e_W, gain_norm,
    #                   abs_error_W, windowed_mae_W

    fig = plt.figure(figsize=(14, 12))
    fig.suptitle(f"ARX-RLS internal diagnostics — {label}",
                 fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    x = df["update_idx"]

    # ── 1. Innovation e(t) ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(x, df["innovation_e_W"] * W_TO_KW,
             color="#888888", lw=0.5, alpha=0.6, label="Innovation e(t)")
    # Rolling mean ± std band
    roll_e = df["innovation_e_W"].rolling(200, min_periods=1)
    ax1.plot(x, roll_e.mean() * W_TO_KW,
             color="#E8593C", lw=1.4, label="Rolling mean (200 upd)")
    ax1.axhline(0, color="black", lw=0.8, ls="--")
    ax1.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax1.set_ylabel("Innovation (kW)")
    ax1.set_xlabel("Update index")
    ax1.set_title(
        "Innovation e(t) = y(t) − ŷ(t)   "
        "[should converge to zero-mean noise]"
    )
    ax1.legend(loc="upper right")

    # ── 2. Gain norm ────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.semilogy(x, df["gain_norm"], color="#3B8BD4", lw=0.8, alpha=0.7)
    ax2.semilogy(x, df["gain_norm"].rolling(100, min_periods=1).mean(),
                 color="#0C447C", lw=1.4, label="Rolling mean (100)")
    ax2.set_ylabel("‖k(t)‖  (log scale)")
    ax2.set_xlabel("Update index")
    ax2.set_title("Gain norm ‖k(t)‖\n[decays as P contracts — model stabilises]")
    ax2.legend()

    # ── 3. Absolute error ───────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(x, df["abs_error_W"] * W_TO_KW,
             color="#888888", lw=0.4, alpha=0.5)
    ax3.plot(x, df["abs_error_W"].rolling(200, min_periods=1).mean() * W_TO_KW,
             color="#E8593C", lw=1.4, label="Rolling mean (200)")
    ax3.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax3.set_ylabel("|Error| (kW)")
    ax3.set_xlabel("Update index")
    ax3.set_title("|e(t)| per update\n[raw + smoothed]")
    ax3.legend()
    ax3.set_ylim(bottom=0)

    # ── 4. Windowed MAE ─────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(x, df["windowed_mae_W"] * W_TO_KW,
             color="#1D9E75", lw=1.2, label="Windowed MAE")
    # Add a horizontal line at the final windowed MAE
    final_wm = df["windowed_mae_W"].iloc[-1]
    ax4.axhline(final_wm * W_TO_KW, color="#0F6E56", lw=1.0, ls="--",
                label=f"Final: {final_wm*W_TO_KW:.2f} kW")
    # Shade the cold-start region (first 5 % of updates)
    cold = int(len(df) * 0.05)
    ax4.axvspan(0, df["update_idx"].iloc[cold], alpha=0.08,
                color="#E8593C", label="Cold-start (~5 %)")
    ax4.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax4.set_ylabel("Windowed MAE (kW)")
    ax4.set_xlabel("Update index")
    ax4.set_title("Windowed MAE (sliding window)\n"
                  "[local view of current accuracy — independent of cold start]")
    ax4.legend(loc="upper right")
    ax4.set_ylim(bottom=0)

    save_or_show(fig, out_dir, "04_arx_convergence_log.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — ARX theta evolution (theta_log.csv)
# ─────────────────────────────────────────────────────────────────────────────

def plot_theta_evolution(theta_path: str, label: str, out_dir=None):
    df = pd.read_csv(theta_path)
    # First column: update_idx; remaining columns: theta components
    update_col = df.columns[0]
    param_cols = [c for c in df.columns if c != update_col]
    x = df[update_col]

    # ── Split params into groups for readability ─────────────────────────────
    ar_cols  = [c for c in param_cols if c.startswith("y(")]
    exo_cols = [c for c in param_cols if not c.startswith("y(")
                and c != "bias"]
    bias_col = [c for c in param_cols if c == "bias"]

    n_rows = 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 11), sharex=True)
    fig.suptitle(f"ARX-RLS parameter (theta) evolution — {label}",
                 fontweight="bold", y=1.01)

    # ── AR coefficients ──────────────────────────────────────────────────────
    ax = axes[0]
    colors_ar = plt.cm.Reds(np.linspace(0.5, 0.9, max(1, len(ar_cols))))
    for i, col in enumerate(ar_cols):
        ax.plot(x, df[col], color=colors_ar[i], lw=1.4, label=col)
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_ylabel("Coefficient value")
    ax.set_title("AR coefficients  [y(t-k) terms — capture autocorrelation]")
    ax.legend(loc="right", framealpha=0.9)

    # ── Exogenous coefficients ───────────────────────────────────────────────
    ax2 = axes[1]
    colors_exo = plt.cm.Blues(np.linspace(0.35, 0.95, max(1, len(exo_cols))))
    for i, col in enumerate(exo_cols):
        ax2.plot(x, df[col], color=colors_exo[i], lw=0.9, alpha=0.85,
                 label=col)
    ax2.axhline(0, color="black", lw=0.6, ls="--")
    ax2.set_ylabel("Coefficient value")
    ax2.set_title("Exogenous coefficients  [weather + time features]")
    ax2.legend(loc="right", framealpha=0.9, ncol=2, fontsize=8)

    # ── Bias ─────────────────────────────────────────────────────────────────
    ax3 = axes[2]
    if bias_col:
        ax3.plot(x, df[bias_col[0]], color="#1D9E75", lw=1.4, label="bias")
        ax3.set_title("Bias term  [baseline load independent of features]")
        ax3.legend()
    ax3.yaxis.set_major_formatter(FuncFormatter(kw_fmt))
    ax3.set_ylabel("Bias (kW equiv.)")
    ax3.set_xlabel(f"Update index")

    fig.tight_layout()
    save_or_show(fig, out_dir, "05_theta_evolution.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Final theta bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_theta_bar(theta_path: str, label: str, out_dir=None):
    df = pd.read_csv(theta_path)
    update_col = df.columns[0]
    param_cols = [c for c in df.columns if c != update_col]

    # Take the last row = final theta
    final = df.iloc[-1][param_cols]

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#E8593C" if "y(" in c else
              "#3B8BD4" if c != "bias" else "#1D9E75"
              for c in param_cols]
    bars = ax.bar(range(len(param_cols)), final.values, color=colors,
                  edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar, val in zip(bars, final.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.01 * abs(final.values).max()) * np.sign(bar.get_height()),
                f"{val:.0f}", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=7, rotation=45)

    ax.set_xticks(range(len(param_cols)))
    ax.set_xticklabels(param_cols, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Coefficient value")
    ax.set_title(f"Final ARX-RLS theta — {label}\n"
                 "Red = AR terms  |  Blue = exogenous  |  Green = bias")

    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#E8593C", label="AR: y(t-k)"),
        Patch(color="#3B8BD4", label="Exogenous: u(t-1)"),
        Patch(color="#1D9E75", label="Bias"),
    ], loc="upper right")

    fig.tight_layout()
    save_or_show(fig, out_dir, "06_theta_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Daily and weekly error patterns
# ─────────────────────────────────────────────────────────────────────────────

def plot_temporal_patterns(df1, label1,
                           df2=None, label2=None,
                           period_sec=600, out_dir=None):
    """Heatmap-style view: mean abs error by hour-of-day and day-of-week."""

    has2 = df2 is not None
    SAMPLES_PER_HOUR = 3600 // period_sec  # = 6 for 600 s

    for df, label, suffix in [(df1, label1, "a"),
                               *([(df2, label2, "b")] if has2 else [])]:
        n_samples = len(df)
        # Hour of day (0–23) and day of week (0–6)
        df = df.copy()
        df["hour_of_day"]  = (df["sample"] // SAMPLES_PER_HOUR) % 24
        df["day_of_week"]  = (df["sample"] // (24 * SAMPLES_PER_HOUR)) % 7

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Temporal error patterns — {label}", fontweight="bold")

        # ── Mean |error| by hour of day ──────────────────────────────────────
        hourly = df.groupby("hour_of_day")["abs_error_W"].mean() * W_TO_KW
        axes[0].bar(hourly.index, hourly.values, color="#3B8BD4", alpha=0.85)
        axes[0].set_xlabel("Hour of day")
        axes[0].set_ylabel("Mean |error| (kW)")
        axes[0].set_title("Mean absolute error by hour of day")
        axes[0].set_xticks(range(0, 24, 2))

        # ── Mean |error| by day of week ──────────────────────────────────────
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily = df.groupby("day_of_week")["abs_error_W"].mean() * W_TO_KW
        axes[1].bar(daily.index, daily.values, color="#E8593C", alpha=0.85)
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(
            [day_names[i] for i in daily.index], rotation=30
        )
        axes[1].set_xlabel("Day of week")
        axes[1].set_ylabel("Mean |error| (kW)")
        axes[1].set_title("Mean absolute error by day of week")

        fig.tight_layout()
        save_or_show(fig, out_dir, f"07_temporal_patterns_{suffix}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 8 — Summary metrics panel
# ─────────────────────────────────────────────────────────────────────────────

def plot_metrics_summary(entries: list, out_dir=None):
    """
    entries: list of (label, metrics_dict)
    Bar chart comparison of MAE, RMSE, R².
    """
    if len(entries) < 1:
        return

    labels = [e[0] for e in entries]
    maes   = [e[1]["mae"] * W_TO_KW for e in entries]
    rmses  = [e[1]["rmse"] * W_TO_KW for e in entries]
    r2s    = [e[1]["r2"] for e in entries]

    x = np.arange(len(labels))
    w = 0.28

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle("Model performance summary", fontweight="bold")

    colors = ["#E8593C", "#3B8BD4", "#1D9E75", "#BA7517"][:len(labels)]

    for ax, vals, title, unit in [
        (axes[0], maes,  "MAE",  "kW"),
        (axes[1], rmses, "RMSE", "kW"),
        (axes[2], r2s,   "R²",   ""),
    ]:
        bars = ax.bar(x, vals, color=colors, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.01,
                    f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(f"{title} ({unit})" if unit else title)
        ax.set_title(title)
        ax.set_ylim(bottom=0 if title != "R²" else None)

    fig.tight_layout()
    save_or_show(fig, out_dir, "08_metrics_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Plot FDL2026 SystemC-AMS ML testbench results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--pred",       required=True,
                   help="Primary predictions CSV (arx / rf / lstm)")
    p.add_argument("--pred2",      default=None,
                   help="Second predictions CSV (optional, for comparison)")
    p.add_argument("--label",      default="Model 1",
                   help="Label for primary model")
    p.add_argument("--label2",     default="Model 2",
                   help="Label for second model")
    p.add_argument("--model-name", default="",
                   help="Title string for plots (e.g. 'ARX-RLS na=2 λ=0.99')")
    p.add_argument("--conv-log",   default=None,
                   help="convergence_log.csv  (ARX-RLS only)")
    p.add_argument("--theta-log",  default=None,
                   help="theta_log.csv  (ARX-RLS only)")
    p.add_argument("--period",     type=int, default=600,
                   help="TDF tick period in seconds (def: 600)")
    p.add_argument("--out-dir",    default=None,
                   help="Directory to save PNG files (omit to display interactively)")
    p.add_argument("--no-temporal", action="store_true",
                   help="Skip the hourly/daily pattern plots")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else None
    model_name = args.model_name or Path(args.pred).stem

    print(f"\n{'─'*60}")
    print(f"  FDL2026 performance plotter")
    print(f"{'─'*60}")
    print(f"  primary  : {args.pred}")
    if args.pred2:
        print(f"  secondary: {args.pred2}")
    if args.conv_log:
        print(f"  conv-log : {args.conv_log}")
    if args.theta_log:
        print(f"  theta-log: {args.theta_log}")
    if out_dir:
        print(f"  output   : {out_dir}/")
    print(f"{'─'*60}\n")

    # ── Load prediction CSVs ─────────────────────────────────────────────────
    print("Loading prediction CSV …")
    df1 = load_predictions(args.pred)
    m1  = compute_metrics(df1)
    print(f"  {args.label}: {m1['n']:,} samples  "
          f"MAE={m1['mae']/1e3:.2f} kW  RMSE={m1['rmse']/1e3:.2f} kW  "
          f"R²={m1['r2']:.4f}")

    df2, m2 = None, None
    if args.pred2:
        df2 = load_predictions(args.pred2)
        m2  = compute_metrics(df2)
        print(f"  {args.label2}: {m2['n']:,} samples  "
              f"MAE={m2['mae']/1e3:.2f} kW  RMSE={m2['rmse']/1e3:.2f} kW  "
              f"R²={m2['r2']:.4f}")

    # ── Figures ──────────────────────────────────────────────────────────────
    print("\nGenerating plots …")

    print("  [1/8] Overview (time series + zoom)")
    plot_overview(df1, m1, args.label, df2, m2, args.label2,
                  out_dir, model_name)

    print("  [2/8] Error distribution")
    plot_error_distribution(df1, m1, args.label, df2, m2, args.label2,
                            out_dir)

    print("  [3/8] MAE convergence curves")
    plot_convergence(df1, args.label, df2, args.label2, out_dir)

    if args.conv_log:
        if Path(args.conv_log).exists():
            print("  [4/8] ARX convergence log (innovation / gain / windowed MAE)")
            plot_arx_convergence_log(args.conv_log, model_name, out_dir)
        else:
            print(f"  [4/8] SKIP — convergence log not found: {args.conv_log}")
    else:
        print("  [4/8] SKIP — no --conv-log provided (ARX-RLS only)")

    if args.theta_log:
        if Path(args.theta_log).exists():
            print("  [5/8] Theta parameter evolution")
            plot_theta_evolution(args.theta_log, model_name, out_dir)
            print("  [6/8] Final theta bar chart")
            plot_theta_bar(args.theta_log, model_name, out_dir)
        else:
            print(f"  [5/8] SKIP — theta log not found: {args.theta_log}")
            print(f"  [6/8] SKIP")
    else:
        print("  [5/8] SKIP — no --theta-log provided (ARX-RLS only)")
        print("  [6/8] SKIP")

    if not args.no_temporal:
        print("  [7/8] Temporal error patterns (hourly / daily)")
        plot_temporal_patterns(df1, args.label, df2, args.label2,
                               args.period, out_dir)
    else:
        print("  [7/8] SKIP — --no-temporal")

    entries = [(args.label, m1)]
    if m2:
        entries.append((args.label2, m2))
    print("  [8/8] Metrics summary bar chart")
    plot_metrics_summary(entries, out_dir)

    print(f"\n{'─'*60}")
    if out_dir:
        print(f"  All plots saved to: {out_dir}/")
    else:
        print("  All plots displayed interactively.")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()