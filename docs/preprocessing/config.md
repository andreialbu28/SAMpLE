# Preprocessing Config Reference

Config file: `config.json` in `00_preprocessing_data/Tetuan_Dataset/`.

## Full schema

```json
{
  "paths": {
    "raw_data":    "Tetuan_City_Power_Consumption.csv",
    "output_dir":  "./output"
  },
  "data": {
    "datetime_column": "DateTime",
    "zone_columns": [
      "Zone 1 Power Consumption",
      "Zone 2 Power Consumption",
      "Zone 3 Power Consumption"
    ],
    "target_column":   "Zone 1 Power Consumption"
  },
  "cleaning": {
    "required_columns": ["Temperature", "Humidity"],
    "value_ranges": {
      "Temperature": [0, 50],
      "Humidity":    [0, 100]
    }
  },
  "features": {
    "cyclical": [
      {"accessor": "hour",      "period": 24},
      {"accessor": "dayofweek", "period": 7},
      {"accessor": "month",     "period": 12}
    ],
    "add_is_weekend":  true,
    "add_total_power": true,
    "contract": [
      "Temperature", "Humidity", "Wind Speed",
      "hour_sin", "hour_cos",
      "dayofweek_sin", "dayofweek_cos",
      "month_sin", "month_cos",
      "is_weekend", "total_power",
      "Zone 1 Power Consumption"
    ]
  },
  "outputs": {
    "cleaned_csv": "cleaned_power_data.csv",
    "norm_params": "normalisation_params.json",
    "report":      "preprocessing_report.txt",
    "figure":      "diagnostic_figure.png"
  }
}
```

## Key decisions

- `value_ranges` is optional — if absent, no range filtering is applied.
- `cyclical` entries auto-generate both sin and cos.
- `contract` is the authoritative list checked by `FeatureEngineer._verify_contract()`.