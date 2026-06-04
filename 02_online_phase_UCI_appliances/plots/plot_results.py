"""
plot_sample_results.py
----------------------
Publication-quality figures for the SAMpLE paper.
Elegant, minimal aesthetic with accent colour and clean typography.

Outputs (PDF vector + PNG preview):
    fig1_offline_comparison.pdf/png
    fig2_sim_fidelity.pdf/png
    fig3_online_results.pdf/png
    fig4_offline_vs_online.pdf/png

Usage:
    python plot_sample_results.py
    python plot_sample_results.py --out ./figures --fmt pdf
"""

import argparse
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

matplotlib.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size":          8.5,
    "axes.titlesize":     9.5,
    "axes.titleweight":   "bold",
    "axes.labelsize":     8,
    "xtick.labelsize":    7.5,
    "ytick.labelsize":    7.5,
    "legend.fontsize":    7.5,
    "legend.framealpha":  0.92,
    "legend.edgecolor":   "#e0e0e0",
    "figure.dpi":         150,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   True,
    "axes.spines.bottom": True,
    "axes.linewidth":     0.6,
    "axes.grid":          True,
    "grid.alpha":         0.18,
    "grid.linewidth":     0.5,
    "grid.color":         "#000000",
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "lines.linewidth":    1.4,
    "patch.linewidth":    0,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "figure.facecolor":   "white",
    "axes.facecolor":     "#FAFAFA",
})

P   = "#534AB7"
P_L = "#B8B4E8"
T   = "#1D9E75"
T_L = "#8ED4BB"
A   = "#D85A30"
G   = "#888780"

OFFLINE = dict(
    labels = ["ARX", "XGB", "RF", "LSTM"],
    r2     = [0.278, 0.235, 0.148, 0.135],
    rmse   = [77.3,  79.6,  83.9,  84.6],
    mae    = [43.0,  48.4,  59.3,  38.0],
)

SIM = dict(
    labels   = ["ARX", "XGB", "RF", "LSTM"],
    py_r2    = [0.278, 0.235, 0.148, 0.135],
    sim_r2   = [0.278, 0.238, 0.148, 0.029],
    py_rmse  = [77.3,  79.6,  83.9,  84.6],
    sim_rmse = [77.3,  79.8,  83.9,  89.6],
)

ONLINE = dict(
    labels = ["Hedge", "NLMS-ARX", "Online-GP", "EW-RLS",
              "GHMM", "Online-GBT", "EKF-MLP", "KRLS-ALD"],
    r2     = [0.879, 0.763, 0.741, 0.648, 0.595, 0.565, 0.472, 0.268],
    rmse   = [31.5,  43.2,  45.2,  52.6,  56.0,  58.5,  64.4,  75.9],
    mae    = [7.0,   20.8,  21.7,  17.1,  23.8,  28.2,  32.9,  38.1],
    time   = [9,     9,     768,   10,    9,     9,     81,    45],
)


def spine_style(ax, left_col="#aaa"):
    ax.spines["left"].set_color(left_col)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#444")


def _save(fig, out_dir, name, fmt, dpi):
    os.makedirs(out_dir, exist_ok=True)
    formats = ["pdf", "png"] if fmt == "pdf" else [fmt]
    for f in formats:
        path = os.path.join(out_dir, f"{name}.{f}")
        fig.savefig(path, format=f, dpi=dpi,
                    facecolor="white", edgecolor="none")
        print(f"  saved -> {path}")
    plt.close(fig)


def fig_offline(out_dir, fmt, dpi):
    labels = OFFLINE["labels"]
    x      = np.arange(len(labels))
    w      = 0.52

    fig = plt.figure(figsize=(6.8, 2.6), facecolor="white")
    gs  = GridSpec(1, 3, figure=fig, wspace=0.42)

    specs = [
        (gs[0], OFFLINE["r2"],   "R2",        (0.0, 0.35), "{:.3f}"),
        (gs[1], OFFLINE["rmse"], "RMSE  (Wh)", (70, 92),   "{:.1f}"),
        (gs[2], OFFLINE["mae"],  "MAE  (Wh)",  (30, 68),   "{:.1f}"),
    ]
    titles = ["R\u00b2", "RMSE (Wh)", "MAE (Wh)"]

    for idx, ((spec, vals, ylabel, ylim, vfmt), title) in enumerate(zip(specs, titles)):
        ax = fig.add_subplot(spec)
        alphas = np.linspace(1.0, 0.55, len(vals))
        for xi, (v, al) in enumerate(zip(vals, alphas)):
            color = matplotlib.colors.to_rgba(P, al)
            ax.bar(xi, v, width=w, color=color, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(title, labelpad=4)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        spine_style(ax, P_L)
        ax.grid(axis="y", zorder=0)

        rng = ylim[1] - ylim[0]
        for xi, v in enumerate(vals):
            ax.text(xi, ylim[0] + rng * 0.03,
                    vfmt.format(v),
                    ha="center", va="bottom",
                    fontsize=6.6, color="white", fontweight="bold", zorder=4)

        best = int(np.argmax(vals) if idx == 0 else np.argmin(vals))
        ax.text(best, ylim[1] * 0.993, "\u2605",
                ha="center", va="top", fontsize=9, color=P, zorder=5)

    fig.suptitle("Offline evaluation \u2014 UCI Appliances  (test split 15%)",
                 fontsize=9.5, fontweight="bold", y=1.04, x=0.5)
    patch = mpatches.Patch(color=P, label="Offline models (ONNX + ORT)")
    fig.legend(handles=[patch], loc="lower center", ncol=1,
               bbox_to_anchor=(0.5, -0.10), frameon=True)

    _save(fig, out_dir, "fig1_offline_comparison", fmt, dpi)


def fig_fidelity(out_dir, fmt, dpi):
    labels  = SIM["labels"]
    x       = np.arange(len(labels))
    w       = 0.32
    lstm_i  = labels.index("LSTM")

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6), facecolor="white")
    fig.suptitle(
        "Python evaluation  vs.  SystemC-AMS TDF simulation",
        fontsize=9.5, fontweight="bold", y=1.04
    )
    fig.subplots_adjust(wspace=0.42)

    pairs = [
        (axes[0], SIM["py_r2"],   SIM["sim_r2"],   "R\u00b2",     (0.0, 0.35), "{:.3f}"),
        (axes[1], SIM["py_rmse"], SIM["sim_rmse"],  "RMSE  (Wh)", (70,  96),   "{:.1f}"),
    ]
    py_patch  = mpatches.Patch(color=P, label="Python")
    sim_patch = mpatches.Patch(color=T, label="SystemC-AMS")

    for ax, py_v, sim_v, ylabel, ylim, vfmt in pairs:
        ax.bar(x - w/2, py_v,  width=w, color=P, zorder=3)
        b2 = ax.bar(x + w/2, sim_v, width=w, color=T, zorder=3)
        b2.patches[lstm_i].set_facecolor(A)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        spine_style(ax)
        ax.grid(axis="y", zorder=0)

        rng = ylim[1] - ylim[0]
        for xi, (pv, sv) in enumerate(zip(py_v, sim_v)):
            ax.text(xi - w/2, ylim[0] + rng*0.03, vfmt.format(pv),
                    ha="center", va="bottom", fontsize=6.2,
                    color="white", fontweight="bold", zorder=4)
            ax.text(xi + w/2, ylim[0] + rng*0.03, vfmt.format(sv),
                    ha="center", va="bottom", fontsize=6.2,
                    color="white", fontweight="bold", zorder=4)

        ax.text(lstm_i + w/2, sim_v[lstm_i] + rng*0.02, "*",
                ha="center", fontsize=11, color=A, fontweight="bold", zorder=5)

    axes[0].legend(handles=[py_patch, sim_patch],
                   loc="upper right", frameon=True)
    note = "*  stateless inference: feature repeated x12 — see text"
    fig.text(0.01, -0.07, note, fontsize=6.5, color=A,
             transform=fig.transFigure, style="italic")

    _save(fig, out_dir, "fig2_sim_fidelity", fmt, dpi)


def fig_online(out_dir, fmt, dpi):
    order  = np.argsort(ONLINE["r2"])
    labels = [ONLINE["labels"][i] for i in order]
    r2     = [ONLINE["r2"][i]     for i in order]
    rmse   = [ONLINE["rmse"][i]   for i in order]
    times  = [ONLINE["time"][i]   for i in order]
    n      = len(labels)
    y      = np.arange(n)
    h      = 0.52

    fig = plt.figure(figsize=(7.2, 3.6), facecolor="white")
    gs  = GridSpec(1, 3, figure=fig, wspace=0.08,
                   left=0.20, right=0.97, top=0.88, bottom=0.12)
    fig.suptitle(
        "Online forecasting \u2014 UCI Appliances  (test split 20%,  3947 samples)",
        fontsize=9.5, fontweight="bold"
    )

    ax0 = fig.add_subplot(gs[0])
    c_r2 = [T if v >= 0.6 else T_L for v in r2]
    bars = ax0.barh(y, r2, height=h, color=c_r2, zorder=3)
    ax0.set_yticks(y); ax0.set_yticklabels(labels, fontsize=7.5)
    ax0.set_xlabel("R\u00b2", fontsize=8)
    ax0.set_xlim(0, 1.08); ax0.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax0.invert_yaxis(); ax0.grid(axis="x", zorder=0)
    spine_style(ax0, T_L)
    ax0.set_title("R\u00b2", fontsize=8.5, pad=6, color=T, fontweight="bold")
    for bar, v in zip(bars, r2):
        ax0.text(max(v - 0.03, 0.02), bar.get_y() + bar.get_height()/2,
                 f"{v:.3f}", va="center", ha="right",
                 fontsize=6.5, color="white", fontweight="bold", zorder=4)

    ax1 = fig.add_subplot(gs[1])
    bars = ax1.barh(y, rmse, height=h, color=T_L, zorder=3)
    bars.patches[int(np.argmin(rmse))].set_facecolor(T)
    ax1.set_yticks(y); ax1.set_yticklabels([])
    ax1.set_xlabel("RMSE (Wh)", fontsize=8)
    ax1.set_xlim(0, 95); ax1.invert_yaxis(); ax1.grid(axis="x", zorder=0)
    spine_style(ax1, "#ddd")
    ax1.set_title("RMSE", fontsize=8.5, pad=6, color=T, fontweight="bold")
    for bar, v in zip(bars, rmse):
        ax1.text(v + 1, bar.get_y() + bar.get_height()/2,
                 f"{v:.1f}", va="center", ha="left",
                 fontsize=6.5, color=G, zorder=4)

    ax2 = fig.add_subplot(gs[2])
    t_col = [A if t >= 100 else T for t in times]
    bars  = ax2.barh(y, times, height=h, color=t_col, zorder=3)
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.set_xlabel("Wall-clock (ms)", fontsize=8)
    ax2.set_xscale("log"); ax2.set_xlim(1, 3000)
    ax2.invert_yaxis(); ax2.grid(axis="x", zorder=0, which="both")
    spine_style(ax2, "#ddd")
    ax2.set_title("Simulation time", fontsize=8.5, pad=6,
                  color=G, fontweight="bold")
    ax2.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v)}")
    )
    for bar, v, c in zip(bars, times, t_col):
        ax2.text(v * 1.15, bar.get_y() + bar.get_height()/2,
                 f"{v} ms", va="center", ha="left",
                 fontsize=6.5, color=c, zorder=4)

    p1 = mpatches.Patch(color=T, label="< 100 ms")
    p2 = mpatches.Patch(color=A, label=">= 100 ms")
    fig.legend(handles=[p1, p2], loc="lower right",
               bbox_to_anchor=(0.97, 0.01), fontsize=7, frameon=True)

    _save(fig, out_dir, "fig3_online_results", fmt, dpi)


def fig_comparison(out_dir, fmt, dpi):
    off_labels = OFFLINE["labels"]
    on_labels  = ONLINE["labels"]
    n_off      = len(off_labels)
    n_on       = len(on_labels)
    all_labels = off_labels + on_labels
    all_r2     = OFFLINE["r2"]   + ONLINE["r2"]
    all_rmse   = OFFLINE["rmse"] + ONLINE["rmse"]
    n          = n_off + n_on
    x          = np.arange(n)
    colors     = [P]*n_off + [T]*n_on
    w          = 0.62

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4),
                             facecolor="white", sharex=True)
    fig.suptitle(
        "Offline (ONNX)  vs.  Online (adaptive) \u2014 all models",
        fontsize=9.5, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(hspace=0.10, left=0.08, right=0.97,
                        top=0.93, bottom=0.18)

    div_kw = dict(color="#aaaaaa", linewidth=0.8,
                  linestyle="--", alpha=0.7, zorder=0)

    for ax, vals, ylabel, ylim, vfmt, best_fn in [
        (axes[0], all_r2,   "R\u00b2",     (0, 1.02), "{:.2f}", np.argmax),
        (axes[1], all_rmse, "RMSE (Wh)", (25, 95),   "{:.1f}", np.argmin),
    ]:
        bars = ax.bar(x, vals, width=w, color=colors, zorder=3, linewidth=0)
        ax.axvline(n_off - 0.5, **div_kw)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.6, n - 0.4)
        ax.grid(axis="y", zorder=0)
        spine_style(ax)

        rng = ylim[1] - ylim[0]
        for xi, v in enumerate(vals):
            ax.text(xi, ylim[0] + rng*0.025, vfmt.format(v),
                    ha="center", va="bottom", fontsize=6.4,
                    color="white", fontweight="bold", zorder=4)

        ax.text((n_off/2 - 0.5)/n, 1.01, "OFFLINE",
                transform=ax.transAxes, ha="center",
                fontsize=7, color=P, fontweight="bold")
        ax.text((n_off + n_on/2 - 0.5)/n, 1.01, "ONLINE",
                transform=ax.transAxes, ha="center",
                fontsize=7, color=T, fontweight="bold")

        for grp_slice, col in [
            (slice(0, n_off), P),
            (slice(n_off, n), T),
        ]:
            sub = list(vals)[grp_slice]
            bi  = grp_slice.start + int(best_fn(sub))
            ax.text(bi, vals[bi] + rng*0.01, "\u2605",
                    ha="center", va="bottom",
                    fontsize=9, color=col, zorder=5)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(all_labels, rotation=38,
                             ha="right", fontsize=7.2)

    off_patch = mpatches.Patch(color=P, label="Offline \u2014 ONNX + ORT")
    on_patch  = mpatches.Patch(color=T, label="Online \u2014 adaptive TDF block")
    fig.legend(handles=[off_patch, on_patch],
               loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), fontsize=7.5, frameon=True)

    _save(fig, out_dir, "fig4_offline_vs_online", fmt, dpi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./figures")
    parser.add_argument("--fmt", default="pdf",
                        choices=["pdf", "png", "svg"])
    parser.add_argument("--dpi", default=300, type=int)
    args = parser.parse_args()

    print(f"[SAMpLE figures]  output={args.out}  format={args.fmt}")
    fig_offline(args.out, args.fmt, args.dpi)
    fig_fidelity(args.out, args.fmt, args.dpi)
    fig_online(args.out, args.fmt, args.dpi)
    fig_comparison(args.out, args.fmt, args.dpi)
    print("[SAMpLE figures]  done.")


if __name__ == "__main__":
    main()