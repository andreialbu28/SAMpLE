"""
data_visualizer.py
------------------
Responsible for all matplotlib/seaborn visualizations.
All parameters are injected via the config dict.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np


class DataVisualizer:
    """
    Generates a multi-panel diagnostic figure for the preprocessed dataset.

    Config keys used:
        visualization.time_series_sample : int   – how many rows to plot in time series
        visualization.figure_size        : list  – [width, height] in inches
        visualization.dpi                : int   – output resolution
        visualization.output_filename    : str   – PNG filename
        paths.output_dir                 : str   – directory to save the figure
        power_zones                      : list  – zone column names
        numeric_columns                  : list  – used for correlation heatmap
    """

    def __init__(self, config: dict):
        viz_cfg                = config["visualization"]
        self.sample_size       = viz_cfg["time_series_sample"]
        self.figure_size       = tuple(viz_cfg["figure_size"])
        self.dpi               = viz_cfg["dpi"]
        self.output_filename   = viz_cfg["output_filename"]
        self.output_dir        = config["paths"]["output_dir"]
        self.power_zones       = config["power_zones"]
        self.numeric_columns   = config["numeric_columns"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot(self, df: pd.DataFrame) -> str:
        """Render all panels, save to disk, return the output path."""
        print("[DataVisualizer] Generating diagnostic figure...")

        fig = plt.figure(figsize=self.figure_size)
        fig.suptitle("Dataset Diagnostic Overview", fontsize=15, fontweight="bold", y=1.01)

        sample = df.head(self.sample_size)

        self._plot_time_series(fig, df, sample, pos=1)
        self._plot_hourly_avg(fig, df, pos=2)
        self._plot_daily_avg(fig, df, pos=3)
        self._plot_distributions(fig, df, pos=4)
        self._plot_correlation_heatmap(fig, df, pos=5)
        self._plot_total_power_hist(fig, df, pos=6)
        self._plot_weekend_vs_weekday(fig, df, pos=7)
        self._plot_monthly_avg(fig, df, pos=8)
        self._plot_scatter_temp_power(fig, df, pos=9)

        plt.tight_layout()

        out_path = os.path.join(self.output_dir, self.output_filename)
        plt.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        print(f"[DataVisualizer] Figure saved → {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # Panels
    # ------------------------------------------------------------------

    def _plot_time_series(self, fig, df, sample, pos):
        ax = fig.add_subplot(3, 3, pos)
        for zone in self.power_zones:
            ax.plot(sample["timestamp"], sample[zone], label=zone, alpha=0.75)
        ax.set_title(f"Power Zones — First {self.sample_size} Samples")
        ax.set_xlabel("Time")
        ax.set_ylabel("Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate()

    def _plot_hourly_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        hourly = df.groupby("hour")[self.power_zones].mean()
        for zone in self.power_zones:
            ax.plot(hourly.index, hourly[zone], marker="o", markersize=3, label=zone)
        ax.set_title("Average Power by Hour of Day")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Avg Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 24, 2))

    def _plot_daily_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily = df.groupby("day_of_week")[self.power_zones].mean()
        x = np.arange(len(days))
        width = 0.25
        for i, zone in enumerate(self.power_zones):
            ax.bar(x + i * width, daily[zone], width=width, label=zone, alpha=0.8)
        ax.set_title("Average Power by Day of Week")
        ax.set_xticks(x + width)
        ax.set_xticklabels(days, fontsize=8)
        ax.set_ylabel("Avg Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, axis="y")

    def _plot_distributions(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        for zone in self.power_zones:
            ax.hist(df[zone], bins=50, alpha=0.55, label=zone, density=True)
        ax.set_title("Power Distribution (density)")
        ax.set_xlabel("Power (W)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_correlation_heatmap(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        env_cols = ["temp_outdoor", "humidity", "wind_speed", "solar_rad", "rainfall"]
        corr_cols = env_cols + self.power_zones
        corr = df[corr_cols].corr()
        sns.heatmap(
            corr,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.4,
            annot_kws={"size": 6},
        )
        ax.set_title("Correlation Heatmap")
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=7, rotation=0)

    def _plot_total_power_hist(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        ax.hist(df["total_power"], bins=60, color="steelblue", alpha=0.8, edgecolor="white")
        ax.axvline(df["total_power"].mean(), color="red", linestyle="--", label=f"Mean: {df['total_power'].mean():.0f}")
        ax.set_title("Total Power Distribution")
        ax.set_xlabel("Total Power (W)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_weekend_vs_weekday(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        labels = ["Weekday", "Weekend"]
        for zone in self.power_zones:
            means = [
                df[df["is_weekend"] == 0][zone].mean(),
                df[df["is_weekend"] == 1][zone].mean(),
            ]
            ax.plot(labels, means, marker="o", label=zone)
        ax.set_title("Weekend vs Weekday Average Power")
        ax.set_ylabel("Avg Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_monthly_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        monthly = df.groupby("month")[self.power_zones].mean()
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        for zone in self.power_zones:
            ax.plot(
                [month_labels[m - 1] for m in monthly.index],
                monthly[zone],
                marker="o",
                markersize=4,
                label=zone,
            )
        ax.set_title("Average Power by Month")
        ax.set_ylabel("Avg Power (W)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=45)

    def _plot_scatter_temp_power(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        # Downsample for readability
        sample = df.sample(min(2000, len(df)), random_state=42)
        sc = ax.scatter(
            sample["temp_outdoor"],
            sample["total_power"],
            c=sample["hour"],
            cmap="plasma",
            alpha=0.4,
            s=6,
        )
        plt.colorbar(sc, ax=ax, label="Hour of day")
        ax.set_title("Temperature vs Total Power (colored by hour)")
        ax.set_xlabel("Outdoor Temperature (°C)")
        ax.set_ylabel("Total Power (W)")
        ax.grid(True, alpha=0.3)