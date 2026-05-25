# Build System

**File:** `build.sh`

A plain `g++` build script. No CMake — keeps the build transparent and
portable to any environment with g++, SystemC, SystemC-AMS, and ONNX Runtime.

## Environment variables

```bash
SYSTEMC_HOME     = /usr/local/systemc
SYSTEMC_AMS_HOME = /usr/local/systemc-ams
ONNXRUNTIME_HOME = ~/FDL2026/deps/onnxruntime-linux-x64-1.20.0
```

Edit these three lines to match your installation paths.

## Build command (what the script runs)

```bash
g++ -std=c++14 -O2 \
    -I${SYSTEMC_HOME}/include \
    -I${SYSTEMC_AMS_HOME}/include \
    -I${ONNXRUNTIME_HOME}/include \
    -Iinclude \
    src/main.cpp \
    -L${SYSTEMC_HOME}/lib-linux64     -lsystemc \
    -L${SYSTEMC_AMS_HOME}/lib-linux64 -lsystemc-ams \
    -L${ONNXRUNTIME_HOME}/lib         -lonnxruntime \
    -Wl,-rpath,${ONNXRUNTIME_HOME}/lib \
    -o build/ml_sim
```

## C++14 requirement

SystemC 2.3.3/2.3.4 is compiled with C++14. The deployment binary must use the
same standard for ABI compatibility. All C++17 features (`std::optional`,
structured bindings, `if constexpr`, `string_view`) have been replaced:

| C++17 feature | C++14 replacement |
|---------------|------------------|
| `std::optional<T>` | NaN / `INT_MIN` sentinels |
| `auto [a, b] = f()` | `std::pair<A,B> r = f(); a=r.first; b=r.second;` |

## Building

```bash
./build.sh          # compiles src/main.cpp → build/ml_sim
./build/ml_sim --help
./build/ml_sim --config sim_xgb.json
```

## Runtime library path

The `-Wl,-rpath` flag bakes the ONNX Runtime library path into the binary so
it does not need `LD_LIBRARY_PATH` at runtime. If you move the `onnxruntime`
directory, rebuild.