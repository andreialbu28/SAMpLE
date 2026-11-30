# Getting started

## 1. Dependencies

Linux x86-64 with `g++` (C++14), CMake ≥ 3.16, `make`, `curl`, Python ≥ 3.10.

```bash
git clone https://github.com/andreialbu28/SAMpLE.git && cd SAMpLE

# SystemC 2.3.3, SystemC-AMS 2.3.4 and ONNX Runtime 1.20 → deps/   (a few minutes)
bash scripts/install_deps.sh
```

Already installed elsewhere? Export `SYSTEMC_HOME`, `SYSTEMC_AMS_HOME` and
`ONNXRUNTIME_HOME` instead. ONNX Runtime is only needed for the `onnx` backend.

## 2. Build and test the library

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest)                  # unit tests
./build/sample_sim --list         # backends and online learners
```

This builds the reference testbench `build/sample_sim`, the example
`build/examples/custom_testbench/custom_testbench` and the tests.
`cmake --install build --prefix <dir>` installs headers and the CMake package
for `find_package(SAMpLE)`.

## 3. First simulation — no data needed

```bash
./build/examples/custom_testbench/custom_testbench
```

A synthetic sensor feeds an online EW-RLS-ARX learner inside a SystemC-AMS
cluster; a power manager consumes its predictions. At the end the module
prints MAE / RMSE / R².

## 4. Python package (for preprocessing and ONNX models)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"
sample-ml --help
```

## 5. Reproduce a case study

```bash
bash examples/tetuan_power/run.sh      # download → preprocess → train 4 models → simulate 12 models
```

See [Examples](examples.md).
