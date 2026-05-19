#!/usr/bin/env bash
# build.sh — plain shell build (no CMake required)
#
# Mirrors the style of the project's existing lstm_systemc/build.sh.
# Override the paths below if your install layout differs.

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${PROJECT_DIR}"

# -----------------------------------------------------------------------------
# Adjust these to match your environment
# -----------------------------------------------------------------------------
: "${SYSTEMC_HOME:=/usr/local/systemc}"
: "${SYSTEMC_AMS_HOME:=/usr/local/systemc-ams}"
: "${ONNXRUNTIME_HOME:=${HOME}/FDL2026/deps/onnxruntime-linux-x64-1.20.0}"

echo "SYSTEMC_HOME     = ${SYSTEMC_HOME}"
echo "SYSTEMC_AMS_HOME = ${SYSTEMC_AMS_HOME}"
echo "ONNXRUNTIME_HOME = ${ONNXRUNTIME_HOME}"

# Sanity checks
[[ -f "${SYSTEMC_HOME}/include/systemc.h"               ]] || { echo "missing systemc.h";        exit 1; }
[[ -f "${SYSTEMC_AMS_HOME}/include/systemc-ams.h"       ]] || { echo "missing systemc-ams.h";    exit 1; }
[[ -f "${ONNXRUNTIME_HOME}/include/onnxruntime_cxx_api.h" ]] || { echo "missing onnxruntime_cxx_api.h"; exit 1; }

# Pick the right SystemC lib dir
if   [[ -f "${SYSTEMC_HOME}/lib-linux64/libsystemc.so"     ]]; then SC_LIBDIR="${SYSTEMC_HOME}/lib-linux64";
elif [[ -f "${SYSTEMC_HOME}/lib/libsystemc.so"             ]]; then SC_LIBDIR="${SYSTEMC_HOME}/lib";
else echo "cannot locate libsystemc.so under ${SYSTEMC_HOME}"; exit 1; fi

if   [[ -f "${SYSTEMC_AMS_HOME}/lib-linux64/libsystemc-ams.so" ]]; then AMS_LIBDIR="${SYSTEMC_AMS_HOME}/lib-linux64";
elif [[ -f "${SYSTEMC_AMS_HOME}/lib/libsystemc-ams.so"         ]]; then AMS_LIBDIR="${SYSTEMC_AMS_HOME}/lib";
else echo "cannot locate libsystemc-ams.so under ${SYSTEMC_AMS_HOME}"; exit 1; fi

ORT_LIBDIR="${ONNXRUNTIME_HOME}/lib"

mkdir -p build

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

echo "[compile] src/main.cpp"
g++ "${CXXFLAGS[@]}" -c src/main.cpp -o build/main.o

echo "[link]    build/rf_sim"
g++ build/main.o -o build/rf_sim "${LDFLAGS[@]}"

echo
echo "Build OK — run:  ./build/rf_sim --help"
