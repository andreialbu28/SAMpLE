#!/usr/bin/env python3
"""
plot_online.py — plot the per-tick CSV of an online simulation (sample_sim output).

Usage:
    python examples/plot_online.py examples/tetuan_power/outputs/simulation/online_ewrls_arx.csv
    python examples/plot_online.py examples/tetuan_power/outputs/simulation/online_ewrls_arx.csv --model EW-RLS-ARX
    python examples/plot_online.py examples/tetuan_power/outputs/simulation/online_ewrls_arx.csv --model Hedge --out my_plot.png
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── palette ────────────────────────────────────────────────────────────────
C_TRUTH    = "#2166ac"   # muted blue   — ground truth
C_PRED     = "#d6604d"   # muted coral  — test prediction
C_FORECAST = "#1a9641"   # forest green — free-running forecast
C_ERR      = "#aaaaaa"   # soft grey    — error fill / reference lines
C_FC_BG    = "#f0f7f0"   # pale green   — forecast region shading

# ── global style ───────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8.5,
    "axes.linewidth":    0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "grid.linewidth":    0.3,
    "lines.antialiased": True,
})


# ── helpers ────────────────────────────────────────────────────────────────

def load(csv_path: str):
    df = pd.read_csv(csv_path)
    actual_col = next((c for c in df.columns if c.startswith("actual_")), None)
    if actual_col is None:
        sys.exit("[plot] ERROR: no 'actual_*' column found in CSV")
    for col in (actual_col, "predicted", "abs_error"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, actual_col


def thin(frame, n: int = 4000):
    """Uniform downsample to ≤ n points — keeps signal shape, speeds rendering."""
    if len(frame) <= n:
        return frame
    idx = np.round(np.linspace(0, len(frame) - 1, n)).astype(int)
    return frame.iloc[idx]


# ── main plot ──────────────────────────────────────────────────────────────

def plot(csv_path: str, model_name: str = "", out_path: str = ""):
    df, actual_col = load(csv_path)
    target = actual_col.replace("actual_", "")

    test   = df[df["status"].isin(["ok", "rejected"])].copy()
    fcst   = df[df["status"] == "forecast"].copy()
    has_fc = len(fcst) > 0
    n_fc   = len(fcst)

    t_test    = thin(test)
    t_fc      = thin(fcst)
    tick_test = t_test["tick"].values
    tick_fc   = t_fc["tick"].values if has_fc else np.array([])

    # ── layout: main + error left │ zoom inset right ──────────────────────
    fig = plt.figure(figsize=(15, 5.5))
    gs  = gridspec.GridSpec(
        2, 2,
        height_ratios=[3, 1],
        width_ratios=[13, 5] if has_fc else [1, 0],
        hspace=0.06, wspace=0.18,
        left=0.06, right=0.97, top=0.93, bottom=0.10,
    )
    ax_main = fig.add_subplot(gs[0, 0])
    ax_err  = fig.add_subplot(gs[1, 0], sharex=ax_main)
    ax_zoom = fig.add_subplot(gs[:, 1]) if has_fc else None

    # ── forecast region shading ────────────────────────────────────────────
    if has_fc:
        for a in (ax_main, ax_err):
            a.axvspan(tick_fc[0], tick_fc[-1],
                      color=C_FC_BG, alpha=0.70, zorder=1, lw=0)
            a.axvline(tick_fc[0], color="#cccccc", lw=0.5, ls="--", zorder=2)

    # ── main panel: three ultra-thin series ────────────────────────────────
    ax_main.plot(tick_test, t_test[actual_col],
                 color=C_TRUTH, lw=0.55, ls="-", alpha=0.90, zorder=3)
    ax_main.plot(tick_test, t_test["predicted"],
                 color=C_PRED,  lw=0.45, ls="-", alpha=0.78, zorder=4)
    if has_fc:
        ax_main.plot(tick_fc, t_fc["predicted"],
                     color=C_FORECAST, lw=1.3, ls="-", zorder=5)

    legend_handles = [
        Line2D([0],[0], color=C_TRUTH,    lw=1.5, ls="-",
               label="Ground truth  (test)"),
        Line2D([0],[0], color=C_PRED,     lw=1.2, ls="-",
               label="Prediction  (test)"),
    ]
    if has_fc:
        legend_handles.append(
            Line2D([0],[0], color=C_FORECAST, lw=1.5, ls="-",
                   label=f"Forecast  ({n_fc} steps)"))

    ax_main.legend(
        handles=legend_handles, loc="upper left",
        frameon=True, framealpha=0.88, edgecolor="#dddddd",
        fancybox=False, borderpad=0.6, labelspacing=0.35)

    model_tag = f" — {model_name}" if model_name else ""
    ax_main.set_title(
        f"Online estimator{model_tag}:  "
        f"{len(test):,} test samples  +  {n_fc:,} forecast steps",
        pad=6, fontweight="normal")
    ax_main.set_ylabel(f"{target}  ", labelpad=6)
    ax_main.grid(axis="y", alpha=0.25, lw=0.3)
    ax_main.grid(axis="x", alpha=0.15, lw=0.3)
    ax_main.spines[["top", "right"]].set_visible(False)
    ax_main.tick_params(labelbottom=False)

    # ── error panel ────────────────────────────────────────────────────────
    ax_err.fill_between(tick_test, 0, t_test["abs_error"],
                        color=C_PRED, alpha=0.18, lw=0, zorder=2)
    ax_err.plot(tick_test, t_test["abs_error"],
                color=C_PRED, lw=0.35, alpha=0.60, zorder=3)

    mae  = test["abs_error"].mean()
    rmse = float(np.sqrt((test["abs_error"] ** 2).mean()))
    ax_err.axhline(mae,  color=C_ERR, lw=0.7, ls="--", zorder=4)
    ax_err.axhline(rmse, color=C_ERR, lw=0.5, ls=":",  zorder=4)
    ax_err.text(tick_test[-1] - 60, mae  * 1.08,
                f"MAE {mae:.0f} W",  ha="right", fontsize=7.5, color="#999999")
    ax_err.text(tick_test[-1] - 60, rmse * 1.08,
                f"RMSE {rmse:.0f} W", ha="right", fontsize=7.5, color="#aaaaaa")

    if has_fc:
        ax_err.axvspan(tick_fc[0], tick_fc[-1],
                       color=C_FC_BG, alpha=0.70, zorder=1, lw=0)
        ax_err.axvline(tick_fc[0], color="#cccccc", lw=0.5, ls="--", zorder=2)

    ax_err.set_ylabel("|error|  ", labelpad=6)
    ax_err.set_xlabel("TDF tick  (10-min steps)", labelpad=6)
    ax_err.set_ylim(bottom=0)
    ax_err.grid(axis="y", alpha=0.22, lw=0.3)
    ax_err.grid(axis="x", alpha=0.12, lw=0.3)
    ax_err.spines[["top", "right"]].set_visible(False)

    # ── forecast zoom inset ────────────────────────────────────────────────
    if has_fc and ax_zoom is not None:
        ctx_n = min(288, len(test))   # 2 days of test context
        ctx   = thin(test.tail(ctx_n), n=600)
        t_ctx = ctx["tick"].values

        ax_zoom.plot(t_ctx, ctx[actual_col],
                     color=C_TRUTH, lw=0.70, ls="-", alpha=0.88, zorder=3)
        ax_zoom.plot(t_ctx, ctx["predicted"],
                     color=C_PRED,  lw=0.55, ls="-", alpha=0.78, zorder=4)
        ax_zoom.axvspan(tick_fc[0], tick_fc[-1],
                        color=C_FC_BG, alpha=0.65, zorder=1, lw=0)
        ax_zoom.axvline(tick_fc[0], color="#cccccc", lw=0.5, ls="--", zorder=2)
        ax_zoom.plot(tick_fc, t_fc["predicted"],
                     color=C_FORECAST, lw=1.4, ls="-", zorder=5)

        # ticks per day from the actual sampling period of the CSV
        dt = float(np.median(np.diff(df["t_sec"].values[:1000]))) or 600.0
        day = max(1, int(round(86400.0 / dt)))
        start = tick_fc[0]
        ax_zoom.set_xlim(t_ctx[0], min(tick_fc[-1], start + 3 * day))
        days = np.arange(-(len(t_ctx) // day), 4)
        ax_zoom.set_xticks(start + days * day)
        ax_zoom.set_xticklabels([f"{d:+d}d" if d else "0" for d in days], fontsize=7.5)

        ax_zoom.set_title("Forecast start (zoom: 2 days before, 3 after)", fontsize=9, pad=5, fontweight="normal")
        ax_zoom.set_ylabel(target, labelpad=4)
        ax_zoom.legend(
            handles=[
                Line2D([0],[0], color=C_TRUTH,    lw=1.3, ls="-",
                       label="Ground truth"),
                Line2D([0],[0], color=C_PRED,     lw=1.1, ls="-",
                       label="Prediction (test)"),
                Line2D([0],[0], color=C_FORECAST, lw=1.4, ls="-",
                       label=f"Forecast ({n_fc} steps)"),
            ],
            loc="upper left", fontsize=7.5,
            frameon=True, framealpha=0.88, edgecolor="#dddddd",
            fancybox=False, borderpad=0.5, labelspacing=0.3)
        ax_zoom.grid(axis="y", alpha=0.22, lw=0.3)
        ax_zoom.grid(axis="x", alpha=0.12, lw=0.3)
        ax_zoom.spines[["top", "right"]].set_visible(False)

    # ── save ──────────────────────────────────────────────────────────────
    out = out_path or csv_path.rsplit(".", 1)[0] + "_plot.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"[plot] saved → {out}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv",     help="per-tick CSV written by build/online_sim")
    ap.add_argument("--model", default="",  help="backend name shown in the title")
    ap.add_argument("--out",   default="",  help="output PNG path (default: <csv>_plot.png)")
    a = ap.parse_args()
    plot(a.csv, a.model, a.out)