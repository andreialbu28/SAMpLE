# DataExporter

**File:** `data_exporter.py`

Persists all preprocessed artifacts to the output directory.

## Files written

| File | Description |
|------|-------------|
| `cleaned_power_data.csv` | Feature-engineered DataFrame; sole Stage 1 input |
| `normalisation_params.json` | Global target stats (reference only) |
| `preprocessing_report.txt` | Operations log with before/after row counts |
| `diagnostic_figure.png` | 9-panel visualisation |

## Notes

The `cleaned_power_data.csv` is the **only file Stage 1 consumes**. The JSON stats
file is for reference — Stage 1 fits its own `StandardScaler` on the training split.

The report includes drop counts so that a future run producing more drops (e.g. after
a data quality regression) is detectable by comparing report files.