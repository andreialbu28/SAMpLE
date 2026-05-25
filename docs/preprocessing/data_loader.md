# DataLoader

**File:** `data_loader.py`

Reads the raw CSV from disk and performs the minimum necessary parsing to produce
a well-typed, chronologically sorted `pd.DataFrame`.

## Responsibilities

- Read CSV with `pd.read_csv()`
- Parse the `DateTime` column to `datetime64`
- Sort chronologically, reset index
- Log shape, column list, and time range

## Design principle

The loader does **not** clean or validate data. This separation means a corrupted CSV
surfaces as a clear parse error, not a confusing downstream failure.

## Error handling

`FileNotFoundError` from `pd.read_csv` and `ValueError` from `pd.to_datetime` are
intentionally not caught. They are configuration errors that should surface loudly,
not be silently swallowed.