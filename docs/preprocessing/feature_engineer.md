# FeatureEngineer

**File:** `feature_engineer.py`

Derives all engineered features. This is where domain knowledge enters the pipeline.

## Features generated

### Cyclical time encodings

Raw time integers are distance-distorted: hour 23 and hour 0 are adjacent on the
clock but maximally distant as integers. Projecting onto the unit circle preserves
circular proximity:

```python
angle   = 2π × value / period
sin_col = sin(angle)
cos_col = cos(angle)
```

| Source | Period | Columns generated |
|--------|--------|-------------------|
| `hour` | 24 | `hour_sin`, `hour_cos` |
| `dayofweek` | 7 | `dayofweek_sin`, `dayofweek_cos` |
| `month` | 12 | `month_sin`, `month_cos` |

### Weekend flag

```python
is_weekend = int(dayofweek >= 5)   # Saturday=5, Sunday=6
```

Binary float32. Lets tree models learn a weekday/weekend split without relying on
the cyclical encoding to implicitly capture it.

### Total power

```python
total_power = Zone1 + Zone2 + Zone3
```

Aggregate load on the distribution network — correlates with temperature-driven HVAC
usage across all zones.

## Contract verification

`_verify_contract()` checks that every column the training pipeline expects is present
in the output DataFrame **before writing the CSV**. This detected a real naming
mismatch (`day_of_week_sin` vs `dow_sin`) as a precise, early error rather than a
silent downstream failure.

!!! warning "Adding new features"
    Any feature added here that training should consume must also be added to the
    contract list, or the mismatch surfaces only at `DataPipeline.build()` — far from
    the source.