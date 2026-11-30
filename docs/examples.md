# Examples

| Folder | What it shows |
|--------|---------------|
| `examples/custom_testbench/` | `sample::MLModule` embedded in a user-defined SystemC-AMS design (no dataset needed) |
| `examples/tetuan_power/` | case study 1 of the paper: city power consumption, Tetouan |
| `examples/uci_appliances/` | case study 2 of the paper: appliance energy use in a low-energy house |

Each case study contains its configurations and a `run.sh` that executes the
whole methodology:

```
data        download the raw dataset (UCI repository, SHA-256 verified)
preprocess  clean + feature engineering, chronological 80/20 split
offline     train ARX, RF, XGBoost and LSTM in Python, then run each ONNX model in SystemC-AMS
online      run the eight native online learners in SystemC-AMS
summary     print R² / RMSE / MAE of every model, next to the Python numbers
```

```bash
bash examples/uci_appliances/run.sh                    # everything
bash examples/uci_appliances/run.sh offline summary    # some steps
MODELS="rf xgb" LEARNERS="hedge gp" bash examples/uci_appliances/run.sh offline online summary
```

Results are written to `examples/<case>/outputs/`. The expected numbers are in
each case study's `README.md`.
