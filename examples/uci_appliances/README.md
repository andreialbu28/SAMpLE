# Case study 2 — UCI Appliances energy

Energy use of the appliances of a low-energy house in Belgium, sampled every
10 minutes for 4.5 months, with indoor temperature/humidity of nine rooms and
weather data ([UCI #374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction),
19 735 rows). Target: `Appliances` (Wh). The target is spiky and only weakly
explained by the features, which makes this the hard case study.

```bash
bash examples/uci_appliances/run.sh          # from the repository root
```

| Step | Config | Result |
|------|--------|--------|
| preprocess | `configs/preprocessing.json` | cyclical encodings (hour, day of week, month, day of year), weekend flag; 80/20 chronological split |
| offline | `configs/training/{arx,rf,xgb,lstm}.json` | ONNX artefacts in `outputs/models/<model>/`, each simulated with `sample_sim` |
| online | `configs/simulation/online.json` | 8 learners on the 13 features listed in the config; `params.eta` is used by `hedge` |

## Results

Produced by `run.sh` (seeded, CPU). R² / RMSE in Wh.

**Offline backend (ONNX in SystemC-AMS)**: last 15 % of the windows. The
SystemC-AMS numbers equal the Python evaluation of the same models.

| Model | ONNX input | SystemC-AMS R² | RMSE | MAE | Python R² / RMSE |
|-------|------------|----------------|------|-----|------------------|
| ARX | `[1, 384]` | 0.2783 | 77.28 | 42.94 | 0.2783 / 77.28 |
| Random Forest | `[1, 32]` | 0.1483 | 83.94 | 59.32 | 0.1483 / 83.94 |
| XGBoost | `[1, 384]` | 0.2348 | 79.57 | 48.38 | 0.2348 / 79.57 |
| LSTM | `[1, 12, 31]` | 0.1685 | 82.92 | 46.51 | 0.1685 / 82.92 |

**Online backend (trained during the simulation)**: last 20 % of the rows,
learners starting from scratch.

| Learner | R² | RMSE | MAE |
|---------|----|------|-----|
| GHMM-Regime (`ghmm`) | 0.4219 | 66.84 | 29.09 |
| Hedge ensemble (`hedge`) | 0.4032 | 69.91 | 28.62 |
| NLMS-ARX (`nlms_arx`) | 0.3822 | 69.66 | 34.52 |
| Online GBT (`gbt`) | 0.3380 | 72.18 | 34.40 |
| EKF-MLP (`ekf_mlp`) | 0.3256 | 72.85 | 37.53 |
| Online GP (`gp`) | 0.2888 | 74.78 | 36.39 |
| EW-RLS-ARX (`ewrls_arx`) | 0.2513 | 76.68 | 29.50 |
| KRLS-ALD (`krls_ald`) | 0.2017 | 79.26 | 40.44 |

## Variant: warm start

The learners can first be trained on the 80 % learning stream (`dataset.train_csv`)
before the simulation starts:

```bash
../../build/sample_sim --config configs/simulation/online.json \
    --set model.type=ewrls_arx \
    --set dataset.train_csv=../../outputs/preprocessing/train_stream.csv
```

| Learner | R² from scratch | R² with warm start |
|---------|-----------------|--------------------|
| EW-RLS-ARX | 0.2513 | 0.5609 |
| GHMM-Regime | 0.4219 | 0.5002 |
| Hedge ensemble | 0.4032 | 0.4398 |
| NLMS-ARX | 0.3822 | 0.4152 |
| Online GBT | 0.3380 | 0.3491 |
| EKF-MLP | 0.3256 | 0.3436 |
| Online GP | 0.2888 | 0.3082 |
| KRLS-ALD | 0.2017 | 0.1213 |
