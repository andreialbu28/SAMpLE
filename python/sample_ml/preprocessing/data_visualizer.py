"""
data_visualizer.py
------------------
9-panel diagnostic figure for a power-consumption dataset.

Config keys used:
    visualization.*
    paths.output_dir
    power_zones
    numeric_columns
    environmental_columns   (the first one is used for the scatter plot)
    dataset_name
"""

import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np


class DataVisualizer:

    def __init__(self, config: dict):
        viz = config["visualization"]
        self.sample_size     = viz["time_series_sample"]
        self.figure_size     = tuple(viz["figure_size"])
        self.dpi             = viz["dpi"]
        self.output_filename = viz["output_filename"]
        self.output_dir      = config["paths"]["output_dir"]
        self.power_zones     = config["power_zones"]
        self.numeric_columns = config["numeric_columns"]
        self.env_columns     = config["environmental_columns"]
        self.dataset_name    = config["dataset_name"]

    def plot(self, df: pd.DataFrame) -> str:
        print("[DataVisualizer] Generating diagnostic figure...")
        fig = plt.figure(figsize=self.figure_size)
        fig.suptitle(f"{self.dataset_name} — Diagnostic Overview",
                     fontsize=15, fontweight="bold", y=1.01)

        sample = df.head(self.sample_size)

        self._plot_time_series(fig, sample, pos=1)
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

    def _plot_time_series(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        for zone in self.power_zones:
            ax.plot(df["timestamp"], df[zone], label=zone, alpha=0.75)
        ax.set_title(f"Power Zones — First {self.sample_size} Samples")
        ax.set_xlabel("Time"); ax.set_ylabel("Power (W)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate()

    def _plot_hourly_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        hourly = df.groupby("hour")[self.power_zones].mean()
        for zone in self.power_zones:
            ax.plot(hourly.index, hourly[zone], marker="o", markersize=3, label=zone)
        ax.set_title("Average Power by Hour")
        ax.set_xlabel("Hour"); ax.set_ylabel("Avg Power (W)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 24, 2))

    def _plot_daily_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        days  = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        daily = df.groupby("day_of_week")[self.power_zones].mean()
        x = np.arange(len(days)); w = 0.25
        for i, zone in enumerate(self.power_zones):
            ax.bar(x + i*w, daily[zone], width=w, label=zone, alpha=0.8)
        ax.set_title("Average Power by Day of Week")
        ax.set_xticks(x + w); ax.set_xticklabels(days, fontsize=8)
        ax.set_ylabel("Avg Power (W)"); ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, axis="y")

    def _plot_distributions(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        for zone in self.power_zones:
            ax.hist(df[zone], bins=50, alpha=0.55, label=zone, density=True)
        ax.set_title("Power Distribution (density)")
        ax.set_xlabel("Power (W)"); ax.set_ylabel("Density")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    def _plot_correlation_heatmap(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        env  = self.env_columns
        corr = df[env + self.power_zones].corr()
        sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, linewidths=0.4, annot_kws={"size": 6})
        ax.set_title("Correlation Heatmap")
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=7, rotation=0)

    def _plot_total_power_hist(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        ax.hist(df["total_power"], bins=60, color="steelblue", alpha=0.8, edgecolor="white")
        ax.axvline(df["total_power"].mean(), color="red", linestyle="--",
                   label=f"Mean: {df['total_power'].mean():.0f}")
        ax.set_title("Total Power Distribution")
        ax.set_xlabel("Total Power (W)"); ax.set_ylabel("Count")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    def _plot_weekend_vs_weekday(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        for zone in self.power_zones:
            means = [df[df["is_weekend"]==0][zone].mean(),
                     df[df["is_weekend"]==1][zone].mean()]
            ax.plot(["Weekday","Weekend"], means, marker="o", label=zone)
        ax.set_title("Weekend vs Weekday Avg Power")
        ax.set_ylabel("Avg Power (W)"); ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _plot_monthly_avg(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        labels  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly = df.groupby("month")[self.power_zones].mean()
        for zone in self.power_zones:
            ax.plot([labels[m-1] for m in monthly.index], monthly[zone],
                    marker="o", markersize=4, label=zone)
        ax.set_title("Average Power by Month")
        ax.set_ylabel("Avg Power (W)"); ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3); ax.tick_params(axis="x", rotation=45)

    def _plot_scatter_temp_power(self, fig, df, pos):
        ax = fig.add_subplot(3, 3, pos)
        sample = df.sample(min(2000, len(df)), random_state=42)
        sc = ax.scatter(sample[self.env_columns[0]], sample["total_power"],
                        c=sample["hour"], cmap="plasma", alpha=0.4, s=6)
        plt.colorbar(sc, ax=ax, label="Hour of day")
        ax.set_title(f"{self.env_columns[0]} vs Total Power (by hour)")
        ax.set_xlabel(self.env_columns[0]); ax.set_ylabel("Total Power (W)")
        ax.grid(True, alpha=0.3)