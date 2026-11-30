# Case study 1 — Tetouan city power consumption

Power consumption of three distribution zones of Tetouan (Morocco), sampled
every 10 minutes during 2017, with temperature, humidity, wind speed and
solar diffuse flows ([UCI #849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city),
52 416 rows). Target: `zone1_power`. The other zones are excluded from the
inputs because they would leak the target.

```bash
bash examples/tetuan_power/run.sh          # from the repository root
```

| Step | Config | Result |
|------|--------|--------|
| preprocess | `configs/preprocessing.json` | cyclical encodings (hour, day of week, month, day of year), weekend flag, total power; 80/20 chronological split |
| offline | `configs/training/{arx,rf,xgb,lstm}.json` | ONNX artefacts in `outputs/models/<model>/`, each simulated with `sample_sim` |
| online | `configs/simulation/online.json` | 8 learners on the 11 features listed in the config, plus a 5 000-tick free-running forecast after the test set; `params.eta` is used by `hedge` |

## Results

Produced by `run.sh` (seeded, CPU).

**Offline backend (ONNX in SystemC-AMS)**: last 15 % of the windows. The
SystemC-AMS numbers equal the Python evaluation of the same models.

| Model | ONNX input | SystemC-AMS R² | RMSE | MAE | Python R² / RMSE |
|-------|------------|----------------|------|-----|------------------|
| ARX | `[1, 240]` | 0.9858 | 721.61 | 503.39 | 0.9858 / 721.61 |
| Random Forest | `[1, 240]` | 0.9736 | 984.09 | 708.66 | 0.9736 / 984.09 |
| XGBoost | `[1, 216]` | 0.9845 | 755.36 | 535.87 | 0.9845 / 755.36 |
| LSTM | `[1, 36, 12]` | 0.8019 | 2696.84 | 2249.77 | 0.8019 / 2696.84 |

**Online backend (trained during the simulation)**: last 20 % of the rows,
learners starting from scratch.

| Learner | R² | RMSE | MAE |
|---------|----|------|-----|
| EW-RLS-ARX (`ewrls_arx`) | 0.9961 | 384.67 | 247.22 |
| NLMS-ARX (`nlms_arx`) | 0.9921 | 549.56 | 375.15 |
| Hedge ensemble (`hedge`) | 0.9920 | 550.12 | 369.71 |
| GHMM-Regime (`ghmm`) | 0.9905 | 603.02 | 398.53 |
| Online GP (`gp`) | 0.9677 | 1108.82 | 746.60 |
| EKF-MLP (`ekf_mlp`) | 0.9576 | 1269.97 | 868.85 |
| Online GBT (`gbt`) | 0.8978 | 1972.73 | 1592.48 |
| KRLS-ALD (`krls_ald`) | 0.8836 | 2104.75 | 1615.67 |

The per-tick CSVs in `outputs/simulation/` also contain the forecast horizon
(`status = forecast`), plotted by:

```bash
python examples/plot_online.py examples/tetuan_power/outputs/simulation/online_ewrls_arx.csv
```
