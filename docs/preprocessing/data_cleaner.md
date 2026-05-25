# DataCleaner

**File:** `data_cleaner.py`

Performs all data quality operations: type coercion, duplicate removal, and NaN
handling. No feature engineering happens here.

## Operations (in order)

1. **Coerce numerics** — `pd.to_numeric(..., errors='coerce')` converts non-parseable
   values to `NaN` rather than raising.
2. **Drop duplicate timestamps** — keeps first occurrence of repeated `DateTime`.
3. **Drop NaN rows** — rows with NaN in required columns are removed; count logged.
4. **Range checks** — configurable bounds per column; out-of-range values become NaN,
   then step 3 re-runs.

## Logging

All operations are printed with before/after row counts. Silent data quality problems
(e.g. 10% of rows dropped) must be visible in the log, not discovered when model
performance degrades.

## Configuration

```json
"cleaning": {
  "required_columns": ["Temperature", "Humidity", "Zone 1 Power Consumption"],
  "value_ranges": {
    "Temperature": [0, 50],
    "Humidity":    [0, 100]
  }
}
```