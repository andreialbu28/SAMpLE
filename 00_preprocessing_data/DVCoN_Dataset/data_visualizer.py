"""
data_visualizer.py
------------------
9-panel diagnostic figure for the power meter dataset.

Panel layout  (3 × 3):
  1. Power time series + status colour bands
  2. Power distribution by canonical status (box plots)
  3. Spike overlay on time series
  4. Rolling mean (all windows) over time
  5. Power vs Current scatter, coloured by status
  6. Power factor by status (bar chart)
  7. State transition timeline (Gantt-style)
  8. Power histogram: BT on vs BT off
  9. Heatmap: mean power per status per minute-bucket
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import pandas as pd


# Colour palette for canonical status labels
STATUS_COLOURS = {
    "NOT_AT_WORK":    "#9e9e9e",
    "NOT_AT_WORK_BT": "#bdbdbd",
    "WORK_REMOTE":    "#42a5f5",
    "WORK_REMOTE_BT": "#1565c0",
    "WORK_OFFICE":    "#66bb6a",
    "WORK_OFFICE_BT": "#2e7d32",
}
DEFAULT_COLOUR = "#ef5350"


class DataVisualizer:
    """
    Config keys used:
        visualization.time_series_sample : int
        visualization.figure_size        : [w, h]
        visualization.dpi                : int
        visualization.output_filename    : str
        paths.output_dir                 : str
        feature_engineering.rolling_windows_sec : list[int]
    """

    def __init__(self, config: dict):
        viz = config["visualization"]
        self.sample_size     = viz["time_series_sample"]
        self.figure_size     = tuple(viz["figure_size"])
        self.dpi             = viz["dpi"]
        self.output_filename = viz["output_filename"]
        self.output_dir      = config["paths"]["output_dir"]
        self.rolling_windows = config["feature_engineering"]["rolling_windows_sec"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot(self, df: pd.DataFrame) -> str:
        print("[DataVisualizer] Generating diagnostic figure...")

        fig = plt.figure(figsize=self.figure_size)
        fig.suptitle("Power Meter — Diagnostic Overview",
                     fontsize=15, fontweight="bold", y=1.01)

        sample = df.head(self.sample_size).copy()

        self._plot_power_timeseries(fig, sample, pos=1)
        self._plot_power_boxplot_by_status(fig, df, pos=2)
        self._plot_spike_overlay(fig, sample, pos=3)
        self._plot_rolling_means(fig, sample, pos=4)
        self._plot_power_vs_current(fig, df, pos=5)
        self._plot_power_factor_bar(fig, df, pos=6)
        self._plot_state_timeline(fig, df, pos=7)
        self._plot_bt_histogram(fig, df, pos=8)
        self._plot_minute_heatmap(fig, df, pos=9)

        plt.tight_layout()

        os.makedirs(self.output_dir, exist_ok=True)
        out_path = os.path.join(self.output_dir, self.output_filename)
        plt.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        print(f"[DataVisualizer] Figure saved → {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # Panels
    # ------------------------------------------------------------------

    def _plot_power_timeseries(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        colours = [STATUS_COLOURS.get(s, DEFAULT_COLOUR) for s in df["status"]]
        ax.scatter(df["time_sec"], df["power_w"], c=colours, s=2, alpha=0.6)
        ax.set_title(f"Power (W) — first {self.sample_size} samples, coloured by status")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Power (W)")
        ax.grid(True, alpha=0.3)

        patches = [mpatches.Patch(color=c, label=s)
                   for s, c in STATUS_COLOURS.items()
                   if s in df["status"].values]
        ax.legend(handles=patches, fontsize=6, loc="upper right")

    def _plot_power_boxplot_by_status(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        statuses = sorted(df["status"].unique())
        data = [df[df["status"] == s]["power_w"].values for s in statuses]
        bp = ax.boxplot(data, patch_artist=True, notch=False, showfliers=False)
        for patch, s in zip(bp["boxes"], statuses):
            patch.set_facecolor(STATUS_COLOURS.get(s, DEFAULT_COLOUR))
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(statuses) + 1))
        ax.set_xticklabels([s.replace("_", "\n") for s in statuses], fontsize=6)
        ax.set_title("Power (W) distribution by status (no outliers)")
        ax.set_ylabel("Power (W)")
        ax.grid(True, alpha=0.3, axis="y")

    def _plot_spike_overlay(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        normal = df[df["is_spike"] == 0]
        spikes = df[df["is_spike"] == 1]
        ax.plot(normal["time_sec"], normal["power_w"],
                color="#42a5f5", linewidth=0.5, alpha=0.7, label="Normal")
        ax.scatter(spikes["time_sec"], spikes["power_w"],
                   color="#ef5350", s=12, zorder=5, label=f"Spikes ({len(spikes)})")
        ax.set_title("Power (W) with spike detection")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_rolling_means(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        ax.plot(df["time_sec"], df["power_w"],
                color="lightgray", linewidth=0.5, alpha=0.8, label="Raw")
        colours_roll = ["#1976d2", "#f57c00", "#388e3c"]
        for i, w in enumerate(self.rolling_windows):
            col_name = f"power_rolling_mean_{w}s"
            if col_name in df.columns:
                ax.plot(df["time_sec"], df[col_name],
                        color=colours_roll[i % len(colours_roll)],
                        linewidth=1.2, label=f"Rolling mean {w}s")
        ax.set_title("Rolling mean power (W)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_power_vs_current(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        sample = df.sample(min(2000, len(df)), random_state=42)
        colours = [STATUS_COLOURS.get(s, DEFAULT_COLOUR) for s in sample["status"]]
        ax.scatter(sample["current_a"], sample["power_w"],
                   c=colours, s=5, alpha=0.5)
        ax.set_title("Power vs Current (coloured by status)")
        ax.set_xlabel("Current (A)")
        ax.set_ylabel("Power (W)")
        ax.grid(True, alpha=0.3)

    def _plot_power_factor_bar(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        if "power_factor" not in df.columns:
            ax.text(0.5, 0.5, "power_factor not available",
                    ha="center", va="center", transform=ax.transAxes)
            return
        pf = df.groupby("status")["power_factor"].mean().sort_values()
        colours = [STATUS_COLOURS.get(s, DEFAULT_COLOUR) for s in pf.index]
        pf.plot(kind="barh", ax=ax, color=colours, alpha=0.8, edgecolor="white")
        ax.set_title("Mean Power Factor by Status")
        ax.set_xlabel("Power Factor")
        ax.set_xlim(0, 1.05)
        ax.axvline(1.0, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.grid(True, alpha=0.3, axis="x")
        ax.set_yticklabels([l.get_text().replace("_", " ") for l in ax.get_yticklabels()],
                           fontsize=7)

    def _plot_state_timeline(self, fig, df, pos):
        """Gantt-style bar showing which state was active over time."""
        ax = fig.add_subplot(3, 3, pos)
        statuses_ordered = list(STATUS_COLOURS.keys())
        status_y = {s: i for i, s in enumerate(statuses_ordered)}

        group_id = df["state_change"].cumsum()
        for _, segment in df.groupby(group_id):
            s = segment["status"].iloc[0]
            t_start = segment["time_sec"].iloc[0]
            t_end   = segment["time_sec"].iloc[-1]
            y       = status_y.get(s, -1)
            ax.barh(y, t_end - t_start, left=t_start, height=0.6,
                    color=STATUS_COLOURS.get(s, DEFAULT_COLOUR), alpha=0.8)

        ax.set_yticks(list(range(len(statuses_ordered))))
        ax.set_yticklabels([s.replace("_", " ") for s in statuses_ordered], fontsize=6)
        ax.set_xlabel("Time (s)")
        ax.set_title("State timeline (Gantt)")
        ax.grid(True, alpha=0.3, axis="x")

    def _plot_bt_histogram(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        bt_on  = df[df["is_bluetooth"] == 1]["power_w"]
        bt_off = df[df["is_bluetooth"] == 0]["power_w"]
        bins = 50
        ax.hist(bt_off, bins=bins, alpha=0.6, color="#42a5f5",
                density=True, label=f"BT off (n={len(bt_off)})")
        ax.hist(bt_on,  bins=bins, alpha=0.6, color="#ef5350",
                density=True, label=f"BT on  (n={len(bt_on)})")
        ax.set_title("Power distribution: BT on vs BT off (density)")
        ax.set_xlabel("Power (W)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_minute_heatmap(self, fig, df, pos):
        """Mean power in 1-minute buckets, by status."""
        ax = fig.add_subplot(3, 3, pos)
        statuses = sorted(df["status"].unique())
        pivot = df.pivot_table(
            index="status", columns="minute", values="power_w", aggfunc="mean"
        )
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                       interpolation="nearest")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([s.replace("_", " ") for s in pivot.index], fontsize=6)
        ax.set_xlabel("Minute of recording")
        ax.set_title("Mean power (W) — status × minute heatmap")
        plt.colorbar(im, ax=ax, label="W")