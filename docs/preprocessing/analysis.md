# DataAnalyzer & DataVisualizer

**File:** `data_analyzer.py`

Computes statistical summaries and produces a diagnostic figure. Neither output is
consumed downstream — they exist for human inspection before committing to a training run.

## Analyzer output (stdout)

- Shape (rows × columns)
- `df.describe()` for all numeric columns
- Missing value counts per column
- First and last timestamps
- Target distribution: min, mean, std, max, percentiles

## Visualizer — 9-panel diagnostic figure

| Panel | Content |
|-------|---------|
| 1 | Zone 1 power — full year time series |
| 2 | Zone 2 power — full year time series |
| 3 | Zone 3 power — full year time series |
| 4 | Temperature distribution histogram |
| 5 | Humidity distribution histogram |
| 6 | Power vs temperature scatter |
| 7 | Hourly average power — box plot |
| 8 | Day-of-week average power |
| 9 | Month-of-year average power |

These panels expose seasonal patterns, outliers, and the temperature–load relationship
the model must learn.