# Power Meter Preprocessing Pipeline

Modular, config-driven preprocessing pipeline for **1-second-resolution power meter recordings**. The dataset captures voltage, current, and power at 5 V while an operator transitions between different work states (office, remote, idle) with or without Bluetooth active.

All paths and parameters live in `config.json` — nothing is hardcoded in the source.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Quick Start](#2-quick-start)
3. [Dataset Description](#3-dataset-description)
4. [Configuration Reference](#4-configuration-reference)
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
├── main.py                           # Orchestrator — runs all 6 stages
│
├── data_loader.py                    # Stage 1: CSV parsing + time column
├── data_cleaner.py                   # Stage 2: Type coercion + status normalisation
├── feature_engineer.py               # Stage 3: Electrical, rolling, spike, state features
├── data_analyzer.py                  # Stage 4: Statistics + domain insights
├── data_visualizer.py                # Stage 5: 9-panel diagnostic figure
├── data_exporter.py                  # Stage 6: CSVs + text report
│
└── preprocessing_phase_output/       # Created automatically on first run
    ├── cleaned_power_data.csv
    ├── normalization_params.csv
    ├── energy_summary_by_status.csv
    ├── data_analysis.png
    └── preprocessing_report.txt
```

---

## 2. Quick Start

```bash
pip install pandas numpy matplotlib
```

Update `config.json` with the actual path to your CSV:

```json
"paths": {
  "dataset":    "../datasets/power_meter_log.csv",
  "output_dir": "./preprocessing_phase_output"
}
```

Then run:

```bash
python main.py
# or with a custom config:
python main.py --config ../configs/other.json
```

---

## 3. Dataset Description

One row per second. Four active data columns plus a status label.

| Column | Raw format | Description |
|---|---|---|
| `time` | `HH:MM:SS` | Timestamp (no date, starts at 00:00:01) |
| `voltage_v` | EU float e.g. `5` | Supply voltage — constant 5 V |
| `current_a` | EU float e.g. `"2,18E-01"` | Measured current (A) |
| `power_w` | EU float e.g. `"1,09E+00"` | Measured power (W) |
| `status` | string | Work state label (see below) |

**EU numeric format**: values use comma as the decimal separator (`2,18E-01` = 0.218). The loader converts these automatically.

**Status labels** — raw CSV → canonical code:

| Raw label | Canonical code | Meaning |
|---|---|---|
| `Not at Work` | `NOT_AT_WORK` | Device idle, no active work |
| `Not at Work Bluetooth` | `NOT_AT_WORK_BT` | Idle with Bluetooth on |
| `At Work (In the Office)` | `WORK_OFFICE` | Active work at desk |
| `At Work (In the Office) Bluetooth` | `WORK_OFFICE_BT` | Desk work + Bluetooth |
| `At Work (Not in the office) ` | `WORK_REMOTE` | Active work, not at desk |
| `At Work (Not in the office) Bluetooth` | `WORK_REMOTE_BT` | Remote work + Bluetooth |

**Format quirks handled by the loader**: trailing garbage columns after the status field, trailing whitespace in status strings, quoted numeric fields.

---

## 4. Configuration Reference

```jsonc
{
  // ── Paths ──────────────────────────────────────────────────────────
  "paths": {
    "dataset":    "../datasets/power_meter_log.csv",
    "output_dir": "./preprocessing_phase_output"
  },

  // ── CSV loader ─────────────────────────────────────────────────────
  "loader": {
    "skip_rows":   1,           // rows to skip before data starts
    "has_header":  false,
    "column_names": ["time", "voltage_v", "current_a", "power_w", "status"],
    "time_format":  "%H:%M:%S",
    "decimal_sep":  ",",        // European decimal separator
    "thousands_sep": "."
  },

  // ── Numeric columns (used for coercion + normalisation) ────────────
  "numeric_columns": ["voltage_v", "current_a", "power_w"],

  // ── Status label mapping ───────────────────────────────────────────
  "status_config": {
    "raw_to_canonical": {
      "Not at Work":                           "NOT_AT_WORK",
      "Not at Work Bluetooth":                 "NOT_AT_WORK_BT",
      "At Work (In the Office)":               "WORK_OFFICE",
      "At Work (In the Office) Bluetooth":     "WORK_OFFICE_BT",
      "At Work (Not in the office) ":          "WORK_REMOTE",
      "At Work (Not in the office) Bluetooth": "WORK_REMOTE_BT"
    },
    "active_work_states": ["WORK_OFFICE", "WORK_OFFICE_BT", "WORK_REMOTE", "WORK_REMOTE_BT"],
    "bluetooth_states":   ["NOT_AT_WORK_BT", "WORK_OFFICE_BT", "WORK_REMOTE_BT"]
  },

  // ── Feature engineering ────────────────────────────────────────────
  "feature_engineering": {
    "rolling_windows_sec":    [5, 10, 30],  // rolling window sizes (seconds = samples)
    "spike_threshold_sigma":  2.5           // z-score above which a sample is a spike
  },

  // ── Visualisation ──────────────────────────────────────────────────
  "visualization": {
    "time_series_sample": 600,
    "figure_size": [20, 14],
    "dpi": 150,
    "output_filename": "data_analysis.png"
  },

  // ── Output filenames ───────────────────────────────────────────────
  "outputs": {
    "cleaned_data_filename": "cleaned_power_data.csv",
    "norm_params_filename":  "normalization_params.csv",
    "report_filename":       "preprocessing_report.txt"
  }
}
```

---

## 5. Pipeline Stages

### Stage 1 — `DataLoader`

Reads the CSV line by line, splitting on commas while respecting quoted fields (the status column sometimes contains commas inside quotes). The 5 logical columns are extracted; all trailing garbage columns are discarded. EU numeric strings (`2,18E-01`) are converted to Python-parseable format before the DataFrame is built. The `time` column is parsed to `time_sec` (seconds from midnight) for arithmetic convenience.

### Stage 2 — `DataCleaner`

Three steps in order: numeric coercion (`pd.to_numeric(errors='coerce')`), status label normalisation (strips whitespace, maps raw strings to canonical codes via `config.json`), and NaN row removal. Unmapped labels are reported by name and count so you can extend the mapping without touching any Python.

### Stage 3 — `FeatureEngineer`

Derives 15+ new columns, grouped by purpose:

| Group | Features |
|---|---|
| **Temporal** | `minute`, `second_of_minute`, `second_of_session` |
| **Status** | `is_active_work` (0/1), `is_bluetooth` (0/1), `status_int` (ordinal encoding) |
| **Electrical** | `apparent_power_va` (V×I), `power_factor` (P/S, clamped 0–1) |
| **Rolling** | `power_rolling_mean_Ns`, `power_rolling_std_Ns`, `power_rolling_max_Ns` for each configured window |
| **Spike** | `is_spike` (|z-score| > threshold) |
| **State** | `state_change` (1 at each transition), `seconds_in_state` (elapsed seconds in current run) |

### Stage 4 — `DataAnalyzer`

Computes and prints seven analyses:

| Analysis | What it tells you |
|---|---|
| Dataset overview | Duration, sample rate, transition count, spike count |
| Statistical summary | describe().T for voltage, current, power, apparent power, power factor |
| Per-status power stats | Mean/std/min/max power broken down by canonical state |
| Transition analysis | Number of segments, mean and max duration per state |
| Spike analysis | Count, rate, mean power vs baseline, excess delta |
| Bluetooth overhead | Mean power with BT on vs off and the delta |
| Power factor by status | Mean and std of power factor per state |

### Stage 5 — `DataVisualizer`

9-panel figure (`data_analysis.png`):

| # | Panel | Purpose |
|---|---|---|
| 1 | Power time series coloured by status | Sanity check, state visibility |
| 2 | Box plots per status (no outliers) | Distribution shape per state |
| 3 | Spike overlay on time series | Spike locations and density |
| 4 | Rolling means (all windows) | Smoothing effect comparison |
| 5 | Power vs Current scatter by status | Linearity check, V=5 V constant |
| 6 | Mean power factor per status (bar) | Electrical efficiency per mode |
| 7 | Gantt state timeline | Visual of state sequence over time |
| 8 | Power histogram: BT on vs BT off | Bluetooth energy overhead |
| 9 | Mean power heatmap: status × minute | Temporal drift and state patterns |

### Stage 6 — `DataExporter`

Writes four files to `output_dir`:

- `cleaned_power_data.csv` — fully processed DataFrame (raw + 15+ engineered columns)
- `normalization_params.csv` — mean/std/min/max per numeric column for downstream scaling
- `energy_summary_by_status.csv` — per-status sample count, mean power, estimated energy (W·s), spike rate
- `preprocessing_report.txt` — plain-text copy of all analysis results

---

## 6. Outputs

```
./preprocessing_phase_output/
│
├── cleaned_power_data.csv            All rows × all columns (raw + engineered)
├── normalization_params.csv          mean / std / min / max per numeric feature
├── energy_summary_by_status.csv      Per-state energy breakdown + spike rates
├── data_analysis.png                 9-panel diagnostic figure
└── preprocessing_report.txt         Full analysis in plain text
```

**`energy_summary_by_status.csv`** format:

```
status,n_samples,mean_power_w,max_power_w,std_power_w,n_spikes,est_energy_Ws,spike_rate_pct
NOT_AT_WORK,9,0.99778,1.09,0.03200,0,8.980,0.0
WORK_OFFICE,3621,1.04210,1.33,0.04100,87,3773.44,2.4
...
```

Use `est_energy_Ws` (= mean_power × n_samples, assuming 1 sample/sec) to compare energy consumed across states.

---

## 7. Class Reference

| Class | File | Public method | Signature |
|---|---|---|---|
| `DataLoader` | `data_loader.py` | `load()` | `() → DataFrame` |
| `DataCleaner` | `data_cleaner.py` | `clean(df)` | `DataFrame → DataFrame` |
| `FeatureEngineer` | `feature_engineer.py` | `transform(df)` | `DataFrame → DataFrame` |
| `DataAnalyzer` | `data_analyzer.py` | `analyze(df)` | `DataFrame → dict` |
| `DataVisualizer` | `data_visualizer.py` | `plot(df)` | `DataFrame → str (path)` |
| `DataExporter` | `data_exporter.py` | `export_all(df, results)` | `DataFrame, dict → dict` |

---

## 8. Extending the Pipeline

### Add a new status label

Edit only `config.json`:

```json
"raw_to_canonical": {
  "At Work (Lab)": "WORK_LAB"
},
"active_work_states": [..., "WORK_LAB"]
```

The cleaner picks it up automatically. If it's a Bluetooth variant, add it to `bluetooth_states` too.

### Change the spike threshold

```json
"spike_threshold_sigma": 3.0
```

### Add a new rolling window

```json
"rolling_windows_sec": [5, 10, 30, 60]
```

`FeatureEngineer` will generate the extra `power_rolling_*_60s` columns automatically.

### Add a new engineered feature

1. Write `_add_your_feature(df) → df` in `feature_engineer.py`.
2. Call it inside `FeatureEngineer.transform()`.

### Swap the dataset

Update `config.json`:

```json
"paths":          { "dataset": "../datasets/other_log.csv" },
"loader":         { "column_names": ["time", "col_a", ...] },
"numeric_columns": ["col_a", ...]
```

---

## 9. Dependencies

Python ≥ 3.8, standard data stack only.

```bash
pip install pandas numpy matplotlib
```

| Package | Used for |
|---|---|
| `pandas` | DataFrame operations, CSV I/O, groupby, rolling |
| `numpy` | Z-score spike detection, sin/cos encoding |
| `matplotlib` | All 9 figure panels |

---

*Part of the FDL2026 SystemC-AMS-ML research pipeline.*