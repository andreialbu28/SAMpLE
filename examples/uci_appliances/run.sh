#!/usr/bin/env bash
# =============================================================================
# Reproduces the UCI Appliances energy case study of the SAMpLE paper.
#
#   bash examples/uci_appliances/run.sh [step ...]
#
# steps (default: all of them, in this order)
#   data        download the raw dataset into data/
#   preprocess  clean + feature-engineer, then chronological 80/20 split
#   offline     train ARX, RF, XGBoost, LSTM in Python, run each ONNX model in SystemC-AMS
#   online      run every native online learner in SystemC-AMS
#   summary     print the results table
#
# Environment
#   PYTHON     Python with sample_ml installed       (default: python3)
#   SAMPLE_SIM path of the sample_sim binary          (default: <repo>/build/sample_sim)
#   MODELS     offline models to train               (default: "arx rf xgb lstm")
#   LEARNERS   online learners to run                (default: all eight)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
SIM="${SAMPLE_SIM:-${ROOT}/build/sample_sim}"
MODELS="${MODELS:-arx rf xgb lstm}"
LEARNERS="${LEARNERS:-nlms_arx ewrls_arx hedge ghmm ekf_mlp krls_ald gbt gp}"
CFG="${HERE}/configs"
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(data preprocess offline online summary)

need_sim() {
    [[ -x "${SIM}" ]] || { echo "sample_sim not found at ${SIM}: build it (see README) or set SAMPLE_SIM" >&2; exit 1; }
}

for step in "${STEPS[@]}"; do
    case "${step}" in
    data)
        "${PYTHON}" "${ROOT}/examples/download_data.py" uci_appliances ;;
    preprocess)
        "${PYTHON}" -m sample_ml preprocess --config "${CFG}/preprocessing.json"
        "${PYTHON}" -m sample_ml split      --config "${CFG}/preprocessing.json" ;;
    offline)
        need_sim
        for m in ${MODELS}; do
            "${PYTHON}" -m sample_ml train --config "${CFG}/training/${m}.json"
            "${SIM}" --config "${HERE}/outputs/models/${m}/sim_config.json"
        done ;;
    online)
        need_sim
        for t in ${LEARNERS}; do
            "${SIM}" --config "${CFG}/simulation/online.json" \
                     --set "model.type=${t}" \
                     --set "simulation.output_csv=../../outputs/simulation/online_${t}.csv"
        done ;;
    summary)
        "${PYTHON}" "${ROOT}/examples/summarize.py" "${HERE}" ;;
    *)
        echo "unknown step '${step}' (data preprocess offline online summary)" >&2; exit 1 ;;
    esac
done
