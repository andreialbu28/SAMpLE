#!/usr/bin/env bash
# build.sh — unified build script for FDL2026 SystemC-AMS ML testbench
#
# Usage:
#   bash build.sh rf        # builds build/rf_sim
#   bash build.sh lstm      # builds build/lstm_sim
#   bash build.sh arx       # builds build/arx_sim
#   bash build.sh rff       # builds build/rff_sim
#   bash build.sh online    # builds build/online_sim  (no ONNX needed)
#   bash build.sh validate  # builds build/validate    (no SystemC needed)
#   bash build.sh all       # builds all of the above
#
# The script is meant to be run from the repo root (FDL2026/).
# It references include/ (shared headers) and models/<target>/main.cpp.

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${PROJECT_DIR}"

# ─────────────────────────────────────────────────────────────
# Path configuration — override via environment if needed
# ─────────────────────────────────────────────────────────────
: "${SYSTEMC_HOME:=/usr/local/systemc}"
: "${SYSTEMC_AMS_HOME:=/usr/local/systemc-ams}"
: "${ONNXRUNTIME_HOME:=../deps/onnxruntime-linux-x64-1.20.0}"

echo "SYSTEMC_HOME     = ${SYSTEMC_HOME}"
echo "SYSTEMC_AMS_HOME = ${SYSTEMC_AMS_HOME}"
echo "ONNXRUNTIME_HOME = ${ONNXRUNTIME_HOME}"

# ─────────────────────────────────────────────────────────────
# Sanity checks
# ─────────────────────────────────────────────────────────────
[[ -f "${SYSTEMC_HOME}/include/systemc.h"                 ]] || { echo "ERROR: missing systemc.h";             exit 1; }
[[ -f "${SYSTEMC_AMS_HOME}/include/systemc-ams.h"         ]] || { echo "ERROR: missing systemc-ams.h";         exit 1; }
[[ -f "${ONNXRUNTIME_HOME}/include/onnxruntime_cxx_api.h" ]] || { echo "ERROR: missing onnxruntime_cxx_api.h"; exit 1; }

# ─────────────────────────────────────────────────────────────
# Locate library directories
# ─────────────────────────────────────────────────────────────
if   [[ -f "${SYSTEMC_HOME}/lib-linux64/libsystemc.so"     ]]; then SC_LIBDIR="${SYSTEMC_HOME}/lib-linux64"
elif [[ -f "${SYSTEMC_HOME}/lib/libsystemc.so"             ]]; then SC_LIBDIR="${SYSTEMC_HOME}/lib"
else echo "ERROR: cannot locate libsystemc.so"; exit 1; fi

if   [[ -f "${SYSTEMC_AMS_HOME}/lib-linux64/libsystemc-ams.so" ]]; then AMS_LIBDIR="${SYSTEMC_AMS_HOME}/lib-linux64"
elif [[ -f "${SYSTEMC_AMS_HOME}/lib/libsystemc-ams.so"         ]]; then AMS_LIBDIR="${SYSTEMC_AMS_HOME}/lib"
else echo "ERROR: cannot locate libsystemc-ams.so"; exit 1; fi

ORT_LIBDIR="${ONNXRUNTIME_HOME}/lib"

mkdir -p build

# ─────────────────────────────────────────────────────────────
# Common flags
# ─────────────────────────────────────────────────────────────
CXXFLAGS=(
    -std=c++14 -O2 -Wall -Wextra -Wno-unused-parameter
    -I"${PROJECT_DIR}/include"
    -I"${SYSTEMC_HOME}/include"
    -I"${SYSTEMC_AMS_HOME}/include"
    -I"${ONNXRUNTIME_HOME}/include"
)

LDFLAGS=(
    -L"${AMS_LIBDIR}"  -Wl,-rpath,"${AMS_LIBDIR}"
    -L"${SC_LIBDIR}"   -Wl,-rpath,"${SC_LIBDIR}"
    -L"${ORT_LIBDIR}"  -Wl,-rpath,"${ORT_LIBDIR}"
    -lsystemc-ams -lsystemc -lonnxruntime -lpthread -lm
)

# Shared link flags for targets that do NOT need ONNX Runtime
NO_ORT_LDFLAGS=(
    -L"${AMS_LIBDIR}"  -Wl,-rpath,"${AMS_LIBDIR}"
    -L"${SC_LIBDIR}"   -Wl,-rpath,"${SC_LIBDIR}"
    -lsystemc-ams -lsystemc -lpthread -lm
)

# ─────────────────────────────────────────────────────────────
# Build functions
# ─────────────────────────────────────────────────────────────
build_rf() {
    echo ""
    echo "══════════════════════════════════════════"
    echo "  Building RF testbench → build/rf_sim"
    echo "══════════════════════════════════════════"
    echo "[compile] models/rf/main.cpp"
    g++ "${CXXFLAGS[@]}" -c models/rf/main.cpp -o build/rf_main.o
    echo "[link]    build/rf_sim"
    g++ build/rf_main.o -o build/rf_sim "${LDFLAGS[@]}"
    echo "✅ RF build OK"
}

build_lstm() {
    echo ""
    echo "══════════════════════════════════════════"
    echo "  Building LSTM testbench → build/lstm_sim"
    echo "══════════════════════════════════════════"
    echo "[compile] models/lstm/main.cpp"
    g++ "${CXXFLAGS[@]}" -c models/lstm/main.cpp -o build/lstm_main.o
    echo "[link]    build/lstm_sim"
    g++ build/lstm_main.o -o build/lstm_sim "${LDFLAGS[@]}"
    echo "✅ LSTM build OK"
}

build_arx() {
    echo ""
    echo "══════════════════════════════════════════════════════"
    echo "  Building ARX-RLS online testbench → build/arx_sim"
    echo "══════════════════════════════════════════════════════"
    echo "[compile] /home/andrei28/FDL2026/ONLINE_ARX_Tetuan/src/main.cpp"
    g++ "${CXXFLAGS[@]}" -c /home/andrei28/FDL2026/ONLINE_ARX_Tetuan/src/main.cpp -o build/arx_main.o
    echo "[link]    build/arx_sim"
    g++ build/arx_main.o -o build/arx_sim "${NO_ORT_LDFLAGS[@]}"
    echo "✅ ARX build OK"
}

build_rff() {
    echo ""
    echo "══════════════════════════════════════════════════════"
    echo "  Building RFF-RLS online testbench → build/rff_sim"
    echo "══════════════════════════════════════════════════════"
    echo "[compile] /home/albu/FDL2026/tests/ONLINE_RFF_RLS_Tetuan/src/main.cpp"
    g++ "${CXXFLAGS[@]}" -c /home/albu/FDL2026/tests/ONLINE_RFF_RLS_Tetuan/src/main.cpp -o build/rff_main.o
    echo "[link]    build/rff_sim"
    g++ build/rff_main.o -o build/rff_sim "${NO_ORT_LDFLAGS[@]}"
    echo "✅ RFF build OK"
}

build_online() {
    echo ""
    echo "══════════════════════════════════════════════════════════════════════"
    echo "  Building online ML testbench → build/online_sim"
    echo "  MODEL  Backend               Cost/tick"
    echo "    0    NLMS-ARX              O(d)"
    echo "    1    EW-RLS-ARX            O(d²)   ← default"
    echo "    2    Hedge-Ensemble        O(K)"
    echo "    3    GHMM-Regime           O(S²+Sd)"
    echo "    4    EKF-MLP               O(W²)"
    echo "    5    KRLS-ALD              O(m²)"
    echo "    6    Online-GBT            O(T)"
    echo "    7    Online-GP             O(W³/amortised)"
    echo "  Select:  ONLINE_MODEL=N bash build.sh online  (default N=1)"
    echo "══════════════════════════════════════════════════════════════════════"
    local MODEL="${ONLINE_MODEL:-1}"
    if [[ "${MODEL}" -lt 0 || "${MODEL}" -gt 7 ]]; then
        echo "ERROR: ONLINE_MODEL must be 0–7 (got ${MODEL})"
        exit 1
    fi
    echo "[compile] src/main_online.cpp  (MODEL=${MODEL})"
    g++ "${CXXFLAGS[@]}" -DMODEL="${MODEL}" \
        -c src/main_online.cpp -o build/online_main.o
    echo "[link]    build/online_sim"
    g++ build/online_main.o -o build/online_sim "${NO_ORT_LDFLAGS[@]}"
    echo "✅ online build OK  (MODEL=${MODEL})"
}

build_validate() {
    echo ""
    echo "══════════════════════════════════════════════════════════════════════"
    echo "  Building offline validator → build/validate"
    echo "  Pure C++ — no SystemC, no ONNX needed"
    echo "══════════════════════════════════════════════════════════════════════"
    echo "[compile] src/validate_offline.cpp"
    # Only the include path matters; no SystemC/ONNX libraries needed.
    g++ -std=c++14 -O2 -Wall -Wextra -Wno-unused-parameter \
        -I"${PROJECT_DIR}/include" \
        src/validate_offline.cpp -o build/validate -lm
    echo "✅ validate build OK"
}

# ─────────────────────────────────────────────────────────────
# Dispatch
# ─────────────────────────────────────────────────────────────
TARGET="${1:-all}"

case "${TARGET}" in
    rf)       build_rf       ;;
    lstm)     build_lstm     ;;
    arx)      build_arx      ;;
    rff)      build_rff      ;;
    online)   build_online   ;;
    validate) build_validate ;;
    all)      build_rf; build_lstm; build_arx; build_rff; build_online; build_validate ;;
    *)
        echo "usage: bash build.sh [rf|lstm|arx|rff|online|validate|all]"
        exit 1
        ;;
esac

echo ""
echo "Run with:"
[[ "${TARGET}" == "rf"       || "${TARGET}" == "all" ]] && echo "  ./build/rf_sim   --help"
[[ "${TARGET}" == "lstm"     || "${TARGET}" == "all" ]] && echo "  ./build/lstm_sim --help"
[[ "${TARGET}" == "arx"      || "${TARGET}" == "all" ]] && echo "  ./build/arx_sim  --help"
[[ "${TARGET}" == "rff"      || "${TARGET}" == "all" ]] && echo "  ./build/rff_sim  --help"
[[ "${TARGET}" == "online"   || "${TARGET}" == "all" ]] && echo "  ./build/online_sim path/to/test_set.csv"
[[ "${TARGET}" == "validate" || "${TARGET}" == "all" ]] && echo "  ./build/validate"