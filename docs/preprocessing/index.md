# Stage 0 — Preprocessing

**Location:** `00_preprocessing_data/Tetuan_Dataset/`

Transforms a raw vendor CSV into a cleaned, feature-rich dataset ready for training.
This is the most dataset-specific stage, but remains config-driven so that adapting
to a new dataset requires only new column mappings — no code changes.

## Pipeline

```mermaid
flowchart LR
    A[DataLoader] --> B[DataCleaner]
    B --> C[FeatureEngineer]
    C --> D[DataAnalyzer]
    D --> E[DataVisualizer]
    E --> F[DataExporter]
    F -->|cleaned_power_data.csv| G["Stage 1 Training"]
```

## Outputs

| File | Description |
|------|-------------|
| `cleaned_power_data.csv` | Cleaned, feature-engineered dataset consumed by Stage 1 |
| `normalisation_params.json` | Global target stats for reference (not used by training) |
| `preprocessing_report.txt` | Statistical summary of all operations and row counts |
| `diagnostic_figure.png` | 9-panel data quality figure |

## Running

```bash
cd 00_preprocessing_data/Tetuan_Dataset/
python main.py
```

## Dataset: Tetuan City Power Consumption

52,416 rows at 10-minute intervals (Jan–Dec 2017). Three power zones; the pipeline
targets Zone 1. Original source: UCI ML Repository.

Raw columns: `DateTime`, `Temperature`, `Humidity`, `Wind Speed`, `Diffuse Flows`,
and three zone power readings.