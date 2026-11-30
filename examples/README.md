# Examples

| Folder | What it shows | Needs |
|--------|---------------|-------|
| [`custom_testbench/`](custom_testbench) | `sample::MLModule` inside a user-defined SystemC-AMS design: a sensor model produces features, an online learner predicts the power, a power manager consumes the prediction | the C++ build only |
| [`tetuan_power/`](tetuan_power) | **Case study 1** of the paper — power consumption of the city of Tetouan | C++ build + `sample_ml[train]` |
| [`uci_appliances/`](uci_appliances) | **Case study 2** of the paper — appliance energy use of a low-energy house | C++ build + `sample_ml[train]` |

## Running a case study

```bash
cmake -S . -B build && cmake --build build -j      # from the repository root
pip install -e ".[train]"
bash examples/tetuan_power/run.sh                  # data → preprocess → offline → online → summary
```

`run.sh` accepts a subset of steps (`data preprocess offline online summary`)
and the environment variables `PYTHON`, `SAMPLE_SIM`, `MODELS`, `LEARNERS`.
Everything it produces stays inside the case study folder:

```
<case>/
├── configs/
│   ├── preprocessing.json         raw CSV → cleaned CSV, 80/20 chronological split
│   ├── training/{arx,rf,xgb,lstm}.json
│   └── simulation/online.json     online backend (learner chosen with --set model.type=...)
├── data/                          raw CSV (downloaded, not tracked)
└── outputs/                       (not tracked)
    ├── preprocessing/             cleaned_data.csv, train_stream.csv, test_set.csv, report, figure
    ├── models/<model>/            ONNX artefact + sim_config.json + sim_predictions.csv
    └── simulation/online_<learner>.csv
```

`summarize.py` prints the table of results; `download_data.py` fetches the
datasets on its own.

The offline models are scored on their own test split: the last 15 % of
the windows built by the training pipeline. The online learners are scored on
the last 20 % of the rows (`test_set.csv`). Compare models within a backend.

## Datasets

Both datasets are public, sampled every 10 minutes, and licensed by their
authors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are
downloaded from the UCI Machine Learning Repository and verified with SHA-256;
they are not redistributed in this repository.

| Case study | Dataset | Rows | Target |
|------------|---------|------|--------|
| `tetuan_power` | [Power Consumption of Tetouan City](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) | 52 416 | `zone1_power` |
| `uci_appliances` | [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | 19 735 | `Appliances` (Wh) |

If you use them, please cite the original authors:

- A. Salam and A. El Hibaoui, "Comparison of Machine Learning Algorithms for the
  Power Consumption Prediction: Case Study of Tetouan city", 6th IRSEC, 2018.
- L. M. Candanedo, V. Feldheim, D. Deramaix, "Data driven prediction models of
  energy use of appliances in a low-energy house", *Energy and Buildings*,
  vol. 140, pp. 81–97, 2017.

## Your own dataset

Copy one of the case-study folders and adapt `configs/`. The preprocessing
config describes the raw columns (names, timestamp format, cyclical features);
the training configs name the target and the columns to exclude; the online
config lists the features fed to the learners. No code changes are needed.
