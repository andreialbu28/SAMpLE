# Power Consumption Preprocessing Pipeline

Modular, config-driven preprocessing pipeline for the **Tetuan City Power Consumption** dataset. Structured around six single-responsibility classes, with every path and parameter declared in one `config.json` — nothing hardcoded in the source.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Quick Start](#2-quick-start)
3. [Configuration](#3-configuration)
4. [Dataset](#4-dataset)
5. [Pipeline Stages](#5-pipeline-stages)
6. [Outputs](#6-outputs)
7. [Class Reference](#7-class-reference)
8. [Extending the Pipeline](#8-extending-the-pipeline)
9. [Dependencies](#9-dependencies)

---

## 1. Project Structure

```
preprocessing/
│
├── config.json                       # Single source of truth for all settings
├── main.py                           # Orchestrator — runs all 6 stages in order
│
├── data_loader.py                    # Stage 1: CSV load + timestamp parsing
├── data_cleaner.py                   # Stage 2: Type coercion + NaN removal
├── feature_engineer.py               # Stage 3: Temporal, cyclical, aggregate features
├── data_analyzer.py                  # Stage 4: Statistics + domain insights
├── data_visualizer.py                # Stage 5: 9-panel diagnostic figure
├── data_exporter.py                  # Stage 6: Cleaned CSV + params + report
│
└── preprocessing_phase_output/       # Created automatically on first run
    ├── cleaned_power_data.csv
    ├── normalization_params.csv
    ├── data_analysis.png
    └── preprocessing_report.txt
```

Each class is fully decoupled — it receives only the `config` dict and a DataFrame, and knows nothing about the other stages. You can replace or extend any one of them without touching the rest.

---

## 2. Quick Start

**Install dependencies**

```bash
pip install pandas numpy matplotlib seaborn
```

**Set your dataset path in `config.json`**

```json
"paths": {
  "dataset":    "../datasets/Tetuan City power consumption.csv",
  "output_dir": "./preprocessing_phase_output"
}
```

**Run**

```bash
# from inside the preprocessing/ directory
python main.py

# or point to a config elsewhere
python main.py --config ../configs/my_config.json
```

**Expected output (abbreviated)**

```
======================================================================
  PREPROCESSING PIPELINE — START   |   2026-05-19 10:00:00
======================================================================

[Config]  dataset    → ../datasets/Tetuan City power consumption.csv
[Config]  output_dir → ./preprocessing_phase_output

STAGE 1 — Data Loading
  [DataLoader] Raw shape: (52416, 9)
  [DataLoader] All timestamps parsed successfully

STAGE 2 — Data Cleaning
  Column               New NaNs       Min          Max
  -------------------------------------------------------
  temp_outdoor                0      3.12        40.88
  humidity                    0     11.00        98.70
  ...
  [DataCleaner] Dropped 0 rows — 52,416 remaining

STAGE 3 — Feature Engineering
  Features added: [hour, day_of_week, month, day_of_year,
                   hour_sin, hour_cos, dow_sin, dow_cos,
                   month_sin, month_cos, is_weekend, total_power]

STAGE 5 — Visualisation
  [DataVisualizer] Figure saved → ./preprocessing_phase_output/data_analysis.png

STAGE 6 — Exporting Outputs
  cleaned_csv  → ./preprocessing_phase_output/cleaned_power_data.csv
  norm_params  → ./preprocessing_phase_output/normalization_params.csv
  report       → ./preprocessing_phase_output/preprocessing_report.txt

======================================================================
  PIPELINE COMPLETE   |   12.4 s   |   52,416 rows × 22 columns
======================================================================
```

---

## 3. Configuration

All behaviour is controlled by `config.json`. You should never need to edit the Python source for routine changes.

```jsonc
{
  // ── Paths ─────────────────────────────────────────────────────────
  "paths": {
    "dataset":    "../datasets/Tetuan City power consumption.csv",
    "output_dir": "./preprocessing_phase_output"
  },

  // ── CSV loader ────────────────────────────────────────────────────
  "loader": {
    "skip_rows":  1,              // rows to skip before data starts
    "has_header": false,          // true if the file has a native header row
    "column_names": [
      "timestamp", "temp_outdoor", "humidity", "wind_speed",
      "solar_rad", "rainfall", "zone1_power", "zone2_power", "zone3_power"
    ],
    "timestamp_formats": [        // tried in order; pandas auto-parse as fallback
      "%m/%d/%Y %H:%M",
      "%d/%m/%Y %H:%M"
    ]
  },

  // ── Column lists ──────────────────────────────────────────────────
  "numeric_columns": [
    "temp_outdoor", "humidity", "wind_speed",
    "solar_rad", "rainfall", "zone1_power", "zone2_power", "zone3_power"
  ],
  "power_zones": ["zone1_power", "zone2_power", "zone3_power"],

  // ── Feature engineering ───────────────────────────────────────────
  "feature_engineering": {
    "cyclical_features": {
      "hour":        { "period": 24  },   // produces hour_sin, hour_cos
      "day_of_week": { "period": 7   },   // produces dow_sin, dow_cos
      "month":       { "period": 12  },
      "day_of_year": { "period": 365 }
    },
    "weekend_threshold_dow": 5            // 5 = Saturday (Monday = 0)
  },

  // ── Visualisation ─────────────────────────────────────────────────
  "visualization": {
    "time_series_sample": 500,            // rows shown in the time-series panel
    "figure_size":        [18, 12],
    "dpi":                150,
    "output_filename":    "data_analysis.png"
  },

  // ── Output filenames (all written inside output_dir) ──────────────
  "outputs": {
    "cleaned_data_filename": "cleaned_power_data.csv",
    "norm_params_filename":  "normalization_params.csv",
    "report_filename":       "preprocessing_report.txt"
  },

  // ── Analysis options ──────────────────────────────────────────────
  "insights": {
    "peak_analysis_zone": "zone1_power"   // zone used for peak-hour report
  }
}
```

### Common adjustments

| Goal | Key to change |
|---|---|
| Use a different dataset | `paths.dataset` |
| Change the output folder | `paths.output_dir` |
| Rename any output file | keys under `outputs` |
| Add a cyclical feature | add entry to `feature_engineering.cyclical_features` |
| Higher-resolution figure | `visualization.dpi` → `300` |
| Analyse a different zone for peak hours | `insights.peak_analysis_zone` |

---

## 4. Dataset

**Source**: [Tetuan City Power Consumption — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/616/power+consumption+of+tetouan+city)

| Column | Description |
|---|---|
| `timestamp` | 10-minute interval, full year 2017 |
| `temp_outdoor` | Outdoor temperature (°C) |
| `humidity` | Relative humidity (%) |
| `wind_speed` | Wind speed (m/s) |
| `solar_rad` | Solar radiation (W/m²) |
| `rainfall` | Diffuse flow / rainfall |
| `zone1_power` | Power consumption — Zone 1 (W) |
| `zone2_power` | Power consumption — Zone 2 (W) |
| `zone3_power` | Power consumption — Zone 3 (W) |

52,416 samples total. No missing values in the original file.

---

## 5. Pipeline Stages

### Stage 1 — `DataLoader`

Reads the CSV, assigns column names from config, and parses the `timestamp` column. The parser tries each format listed in `timestamp_formats` in order, then falls back to pandas auto-parse. Rows that fail entirely become `NaT` and are reported.

### Stage 2 — `DataCleaner`

Applies `pd.to_numeric(errors='coerce')` to every column in `numeric_columns`, then drops any row containing a `NaN`. A per-column conversion table (new NaN count, min, max) is printed so data quality is immediately visible.

### Stage 3 — `FeatureEngineer`

Derives 13 new columns without modifying existing data:

| Feature | Description |
|---|---|
| `hour`, `day_of_week`, `month`, `day_of_year` | Raw temporal components extracted from `timestamp` |
| `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`, `day_of_year_sin/cos` | Cyclical encoding — preserves circular proximity (e.g. hour 23 ≈ hour 0) |
| `is_weekend` | 1 for Saturday / Sunday, 0 otherwise |
| `total_power` | Sum of all three zone columns |

Cyclical encoding uses `sin(2π · value / period)` and `cos(2π · value / period)`. The period for each feature is set in `config.json` under `cyclical_features`.

### Stage 4 — `DataAnalyzer`

Computes and prints a full analysis report:

- Dataset overview — shape, date range, duration, memory usage
- `describe().T` statistical summary across all numeric columns
- Per-zone min / mean / max / std table
- Peak and trough hour for the configured zone
- Weekday vs weekend average per zone
- Pearson correlation matrix: environmental features × power zones

Results are returned as a structured dict (see [Class Reference](#7-class-reference)) and written to disk by the exporter.

### Stage 5 — `DataVisualizer`

Produces a 3×3 figure saved to `output_dir/data_analysis.png`:

| # | Panel | What to look for |
|---|---|---|
| 1 | Power zones — first N samples | Time-series sanity check |
| 2 | Hourly average by zone | Intra-day demand shape; useful for HMM state design |
| 3 | Daily average by day of week | Weekday / weekend structure |
| 4 | Power distributions (density) | Skew, multimodality, outliers |
| 5 | Correlation heatmap | Which env. variables drive which zones |
| 6 | Total power histogram | Overall distribution with mean line |
| 7 | Weekend vs weekday | Per-zone averages side by side |
| 8 | Monthly average by zone | Seasonal effects; relevant for ARX lag selection |
| 9 | Temperature vs total power | Coloured by hour — reveals non-linearity |

### Stage 6 — `DataExporter`

Writes three files to `output_dir`. See [Outputs](#6-outputs) for details.

---

## 6. Outputs

```
./preprocessing_phase_output/
│
├── cleaned_power_data.csv       22 columns, one row per 10-min sample
├── normalization_params.csv     feature / mean / std / min / max
├── data_analysis.png            9-panel diagnostic figure
└── preprocessing_report.txt     full analysis in plain text
```

**`cleaned_power_data.csv`** — the fully processed DataFrame (original 9 columns + 13 engineered features), ready to feed directly into a training script.

**`normalization_params.csv`** — use `mean`/`std` for z-score normalization or `min`/`max` for min-max scaling downstream:

```
feature,mean,std,min,max
temp_outdoor,18.34,7.21,3.12,40.88
humidity,59.83,16.02,11.00,98.70
wind_speed,1.24,1.10,0.00,6.48
...
```

**`data_analysis.png`** — 9-panel diagnostic figure; see Stage 5 for panel descriptions.

**`preprocessing_report.txt`** — plain-text copy of all `DataAnalyzer` results, shareable without Python.

---

## 7. Class Reference

Each class follows the same contract: accepts `config: dict` in `__init__` and exposes a single public method.

| Class | File | Public method | Signature |
|---|---|---|---|
| `DataLoader` | `data_loader.py` | `load()` | `() → DataFrame` |
| `DataCleaner` | `data_cleaner.py` | `clean(df)` | `DataFrame → DataFrame` |
| `FeatureEngineer` | `feature_engineer.py` | `transform(df)` | `DataFrame → DataFrame` |
| `DataAnalyzer` | `data_analyzer.py` | `analyze(df)` | `DataFrame → dict` |
| `DataVisualizer` | `data_visualizer.py` | `plot(df)` | `DataFrame → str (path)` |
| `DataExporter` | `data_exporter.py` | `export_all(df, results)` | `DataFrame, dict → dict (paths)` |

**`DataAnalyzer.analyze()` return structure:**

```python
{
  "overview": {
    "n_samples": int, "n_features": int,
    "date_start": str, "date_end": str,
    "duration_days": int, "missing_values": int, "memory_mb": float
  },
  "statistics":    pd.DataFrame,   # describe().T for all numeric columns
  "zone_ranges":   {
    "zone1_power": { "min": float, "mean": float, "max": float, "std": float },
    ...
  },
  "peak_hour":     {
    "zone": str, "peak_hour": int, "peak_value": float,
    "trough_hour": int, "trough_value": float
  },
  "weekend_split": {
    "zone1_power": { "weekday": float, "weekend": float, "diff": float },
    ...
  },
  "correlations":  pd.DataFrame    # env features × power zones (Pearson)
}
```

---

## 8. Extending the Pipeline

### Add a new engineered feature

1. Add any needed parameter to `config.json` under `feature_engineering`.
2. Write a `_add_your_feature(df) → df` method in `feature_engineer.py`.
3. Call it inside `FeatureEngineer.transform()`.

**Example — adding a `quarter` cyclical feature:**

```json
"cyclical_features": {
  "month":   { "period": 12 },
  "quarter": { "period": 4  }
}
```

Then add `df["quarter"] = ((df["month"] - 1) // 3) + 1` inside `_add_temporal_features`. The existing `_add_cyclical_features` loop picks it up automatically.

### Add a new output file

1. Add a filename key to `config.json` under `outputs`.
2. Write a `_save_your_file(df)` method in `data_exporter.py`.
3. Call it inside `DataExporter.export_all()` and include its path in the returned dict.

### Add a new analysis metric

1. Write a `_your_metric(df)` method in `data_analyzer.py`.
2. Call it inside `DataAnalyzer.analyze()` and store the result in `results`.
3. Add a block in `DataExporter._save_report()` to include it in the text report.

### Swap the dataset entirely

Only `config.json` needs updating — no Python changes required:

```json
"paths":           { "dataset": "../datasets/other_dataset.csv" },
"loader":          { "column_names": ["timestamp", "col_a", "col_b", ...] },
"numeric_columns": ["col_a", "col_b", ...],
"power_zones":     ["col_a", "col_b"]
```

---

## 9. Dependencies

Python ≥ 3.8. No other requirements beyond the standard data stack.

```bash
pip install pandas numpy matplotlib seaborn
```

| Package | Used for |
|---|---|
| `pandas` | DataFrame operations, CSV I/O, timestamp parsing |
| `numpy` | Cyclical sin/cos feature encoding |
| `matplotlib` | All 9 figure panels |
| `seaborn` | Correlation heatmap (Panel 5) |

---

*Part of the FDL2026 SystemC-AMS-ML research pipeline.*